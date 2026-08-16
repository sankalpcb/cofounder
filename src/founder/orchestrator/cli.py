"""CLI entry point.

The orchestrator is API-first by design (spec section 2), so this module holds
wiring and presentation only — no research logic, no memory logic. A FastAPI
entry point later builds the same objects and calls the same sessions.
"""

import os
import uuid

import typer

from founder.agents.competitor import CompetitorAgent
from founder.agents.critic import Critic
from founder.agents.execution import Execution
from founder.agents.ideation import Ideation
from founder.agents.onboarding import DEFAULT_MAX_QUESTIONS, Abandoned, Onboarding
from founder.agents.research import MarketResearch, ResearchError
from founder.agents.scout import SignalScout
from founder.agents.contracts import Verdict
from founder.agents.sourcing import SourcingError
from founder.agents.validation import Validation
from founder.config import ConfigError, Settings, load_settings
from founder.memory.migrate import migrate as run_migrations
from founder.memory.records import Idea, IdeaStatus, RuleViolation
from founder.memory.slice import assemble
from founder.memory.store import MemoryStore, PostgresStore
from founder.models import ModelClient, ModelError
from founder.orchestrator.pipeline import IdeaRun
from founder.orchestrator.render import (
    render_competitor_map,
    render_critique,
    render_digest,
    render_dossier,
    render_execution,
    render_ideas,
    render_interview,
    render_profile,
    render_proposals,
    render_validation,
)
from founder.orchestrator.scheduled import DEFAULT_PER_QUERY, ScoutRun
from founder.orchestrator.session import ResearchSession
from founder.tools.search import RequestsTransport, TavilySearch

app = typer.Typer(help="An agentic system that assists founders through the startup journey.")
ideas_app = typer.Typer(help="Ideas this founder has considered, and why the dead ones died.")
app.add_typer(ideas_app, name="idea")

FOUNDER_OPTION = typer.Option("me", help="Founder handle this run belongs to.")


def build(settings: Settings) -> tuple[MemoryStore, MarketResearch]:
    """Construct the real dependency graph. Replaced wholesale in tests."""
    store = PostgresStore(settings.database_url)
    agent = MarketResearch(
        search=TavilySearch(api_key=settings.tavily_api_key, transport=RequestsTransport()),
        model=ModelClient(api_key=settings.meta_api_key),
        store=store,
    )
    return store, agent


def build_store(settings: Settings) -> MemoryStore:
    """The store alone, for commands that read memory without calling a model."""
    return PostgresStore(settings.database_url)


def build_model(settings: Settings) -> ModelClient:
    return ModelClient(api_key=settings.meta_api_key)


def build_search(settings: Settings) -> TavilySearch:
    return TavilySearch(api_key=settings.tavily_api_key, transport=RequestsTransport())


#: Every specialist takes the same three collaborators, so the wiring is
#: written once. A new specialist is a line here and a command below.
def build_parts(settings: Settings) -> tuple[MemoryStore, ModelClient, TavilySearch]:
    return build_store(settings), build_model(settings), build_search(settings)


SEARCH_AND_MODEL = ("TAVILY_API_KEY", "META_API_KEY")


def _require_idea(store: MemoryStore, founder_id: uuid.UUID, title: str) -> Idea:
    """Find an idea by title, or exit saying how to see what there is.

    Matched case-insensitively because a founder typing their own idea's name
    back is not taking dictation.
    """
    match = next(
        (idea for idea in store.ideas(founder_id) if idea.title.lower() == title.lower()), None
    )
    if match is None:
        typer.echo(f"No idea called {title!r}. `founder idea list` shows what there is.")
        raise typer.Exit(code=1)
    return match


def _slice_for(store: MemoryStore, founder_id: uuid.UUID, task: str, idea: Idea | None = None):
    return assemble(
        store, founder_id=founder_id, task=task, active_idea_id=idea.id if idea else None
    )


def _fail(exc: Exception) -> None:
    typer.echo(f"Failed: {exc}")
    raise typer.Exit(code=1)


def _load_env_file() -> None:
    """Read .env into the environment, without overriding what is already set."""
    from pathlib import Path

    env_file = Path.cwd() / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


def _settings(*required: str) -> Settings:
    """Load configuration, or exit naming what is missing.

    Configuration problems are the founder's to fix, so they get a sentence
    rather than a stack trace — and they are found before any work starts,
    rather than several seconds later inside a provider SDK.
    """
    _load_env_file()
    try:
        settings = load_settings(os.environ)
        settings.require(*required)
    except ConfigError as exc:
        typer.echo(f"Configuration error: {exc}")
        raise typer.Exit(code=1)
    return settings


@app.callback()
def main() -> None:
    """Founder agent. Specialists are added as subcommands as they land."""


@app.command()
def migrate() -> None:
    """Apply any database migrations this checkout has and the database lacks.

    Compose applies migrations only to an empty volume, so a database created
    before a migration was written never sees it. This is how it catches up.
    """
    settings = _settings()
    try:
        result = run_migrations(settings.database_url)
    except Exception as exc:  # pragma: no cover - depends on the local database
        typer.echo(f"Migration failed: {exc}")
        raise typer.Exit(code=1)
    typer.echo(result.summary())


@app.command()
def onboard(
    founder: str = FOUNDER_OPTION,
    max_questions: int = typer.Option(
        DEFAULT_MAX_QUESTIONS, help="Ceiling on the interview, opening questions included."
    ),
) -> None:
    """Interview the founder, and store what they say as profile facts."""
    settings = _settings("META_API_KEY")
    store = build_store(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)

    agent = Onboarding(model=build_model(settings), store=store, max_questions=max_questions)

    def ask(question: str) -> str:
        typer.echo("")
        typer.echo(question)
        try:
            # Blank is a valid answer: a founder who does not want to answer a
            # question should move past it rather than invent something.
            return typer.prompt(">", default="", show_default=False, prompt_suffix=" ")
        # ``typer.Abort``, not ``click.Abort``: Typer vendors its own copy of
        # click, so the Abort raised by typer.prompt is a different class from
        # the one the standalone click package exports. Catching the wrong one
        # is silent -- the interview just dies with Typer's bare "Aborted."
        except (typer.Abort, EOFError):
            # Ctrl-C or Ctrl-D ends the interview; it does not discard it.
            # Everything answered so far is already stored.
            raise Abandoned from None

    try:
        result = agent.run(founder_id=founder_id, ask=ask)
    except ModelError as exc:
        typer.echo(f"\nInterview failed: {exc}")
        raise typer.Exit(code=1)

    typer.echo("")
    typer.echo(render_interview(result))
    typer.echo("")
    typer.echo("`founder profile` shows everything known; `founder onboard` again adds to it.")


@app.command()
def profile(
    founder: str = FOUNDER_OPTION,
    include_stale: bool = typer.Option(
        False, "--include-stale", help="Show facts that have passed their expiry."
    ),
) -> None:
    """Show what the system knows about this founder, and where it learned it."""
    settings = _settings()
    store = build_store(settings)
    founder_id = store.ensure_founder(founder)

    typer.echo(render_profile(store.profile_facts(founder_id, include_stale=include_stale)))


@ideas_app.command("add")
def idea_add(
    title: str = typer.Argument(..., help="Short name for the idea."),
    one_liner: str = typer.Option(..., "--one-liner", help="What it is, in a sentence."),
    founder: str = FOUNDER_OPTION,
) -> None:
    """Record an idea. Recording the same title twice returns the same idea."""
    settings = _settings()
    store = build_store(settings)
    founder_id = store.ensure_founder(founder)

    idea = store.save_idea(founder_id=founder_id, title=title, one_liner=one_liner)
    typer.echo(f"{idea.title} [{idea.status.value}]")


@ideas_app.command("list")
def idea_list(founder: str = FOUNDER_OPTION) -> None:
    """List every idea, alive and dead, with the reason the dead ones died."""
    settings = _settings()
    store = build_store(settings)
    founder_id = store.ensure_founder(founder)

    typer.echo(render_ideas(store.ideas(founder_id)))


@ideas_app.command("kill")
def idea_kill(
    title: str = typer.Argument(..., help="Which idea to kill."),
    reason: str = typer.Option(..., "--reason", help="Why. Required, and kept forever."),
    founder: str = FOUNDER_OPTION,
) -> None:
    """Kill an idea, with the reason that stops it being proposed again."""
    settings = _settings()
    store = build_store(settings)
    founder_id = store.ensure_founder(founder)

    match = next(
        (idea for idea in store.ideas(founder_id) if idea.title.lower() == title.lower()), None
    )
    if match is None:
        typer.echo(f"No idea called {title!r}. `founder idea list` shows what there is.")
        raise typer.Exit(code=1)

    try:
        killed = store.set_idea_status(
            idea_id=match.id, status=IdeaStatus.KILLED, kill_reason=reason
        )
    except RuleViolation as exc:
        typer.echo(f"Refused: {exc}")
        raise typer.Exit(code=1)
    typer.echo(f"{killed.title} killed: {killed.kill_reason}")


@app.command()
def research(
    topic: str = typer.Argument(..., help="What to research, e.g. 'dental practice software'"),
    founder: str = FOUNDER_OPTION,
    idea: str | None = typer.Option(
        None, "--idea", help="Attach the findings to this idea as evidence."
    ),
    max_results: int = typer.Option(8, help="How many sources to gather."),
) -> None:
    """Produce a cited market dossier on TOPIC, informed by this founder's memory."""
    settings = _settings("TAVILY_API_KEY", "META_API_KEY")

    store, agent = build(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)
    session = ResearchSession(agent=agent, store=store)

    try:
        result = session.run(
            founder_id=founder_id, topic=topic, idea_title=idea, max_results=max_results
        )
    except (ResearchError, ModelError) as exc:
        typer.echo(f"Research failed: {exc}")
        raise typer.Exit(code=1)

    # What memory contributed is printed above the dossier, because a founder
    # cannot tell whether an answer used what they told the system unless the
    # system shows its working.
    if not result.memory.is_empty:
        typer.echo(result.memory.render())
        typer.echo("")
    typer.echo(render_dossier(result.research))
    if result.evidence_written:
        typer.echo("")
        typer.echo(f"{result.evidence_written} findings filed as evidence for {result.idea.title}.")


@app.command()
def ideate(
    founder: str = FOUNDER_OPTION,
    about: str | None = typer.Option(
        None, "--about", help="Narrow the search. Without it, your obsessions set the direction."
    ),
    max_results: int = typer.Option(8, help="How many sources to gather."),
) -> None:
    """Propose ideas grounded in your edge and in pain someone actually reported."""
    settings = _settings(*SEARCH_AND_MODEL)
    store, model, search = build_parts(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)

    agent = Ideation(search=search, model=model, store=store)
    memory = _slice_for(store, founder_id, about or "new ideas")

    try:
        result = agent.ideate(
            founder_id=founder_id, memory=memory, focus=about, max_results=max_results
        )
    except (SourcingError, ModelError) as exc:
        _fail(exc)

    typer.echo(render_proposals(result))
    if result.report.proposals:
        typer.echo("")
        typer.echo("`founder idea add \"<title>\" --one-liner \"...\"` keeps one of these.")


@app.command()
def compete(
    title: str = typer.Argument(..., help="Which idea to map the competition for."),
    founder: str = FOUNDER_OPTION,
    broaden: bool = typer.Option(
        False, "--broaden", help="Widen the search after an under-searched first pass."
    ),
    max_results: int = typer.Option(8, help="How many sources to gather."),
) -> None:
    """Map who already exists, what they charge, and who died trying."""
    settings = _settings(*SEARCH_AND_MODEL)
    store, model, search = build_parts(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)
    idea = _require_idea(store, founder_id, title)

    agent = CompetitorAgent(search=search, model=model, store=store)
    try:
        result = agent.map_competition(
            idea=idea.one_liner,
            founder_id=founder_id,
            memory=_slice_for(store, founder_id, idea.one_liner, idea),
            max_results=max_results,
            broaden=broaden,
        )
    except (SourcingError, ModelError) as exc:
        _fail(exc)

    typer.echo(render_competitor_map(result))


@app.command()
def validate(
    title: str = typer.Argument(..., help="Which idea to design tests for."),
    founder: str = FOUNDER_OPTION,
) -> None:
    """Turn an idea into tests that can fail, and write the kill criteria down now."""
    settings = _settings("META_API_KEY")
    store = build_store(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)
    idea = _require_idea(store, founder_id, title)

    try:
        result = Validation(model=build_model(settings)).plan(
            idea=idea,
            founder_id=founder_id,
            memory=_slice_for(store, founder_id, idea.one_liner, idea),
        )
    except ModelError as exc:
        _fail(exc)

    # Stored at plan time, which is the point: the bar is set by a founder who
    # is not yet invested in the result. Spec section 4.4.
    store.save_decision(
        founder_id=founder_id,
        idea_id=idea.id,
        decision=f"kill criteria for {idea.title}: {result.plan.kill_criteria}",
        rationale=result.plan.riskiest_assumption,
    )
    typer.echo(render_validation(result))
    typer.echo("")
    typer.echo("Kill criteria recorded. They were written before the tests ran, on purpose.")


@app.command()
def plan(
    title: str = typer.Argument(..., help="Which idea to plan execution for."),
    founder: str = FOUNDER_OPTION,
) -> None:
    """Scope an MVP, price it, and produce dated actions with owners."""
    settings = _settings("META_API_KEY")
    store = build_store(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)
    idea = _require_idea(store, founder_id, title)

    try:
        result = Execution(model=build_model(settings)).plan(
            idea=idea,
            founder_id=founder_id,
            memory=_slice_for(store, founder_id, idea.one_liner, idea),
        )
    except ModelError as exc:
        _fail(exc)

    typer.echo(render_execution(result))


@app.command()
def critique(
    title: str = typer.Argument(..., help="Which idea to argue against."),
    founder: str = FOUNDER_OPTION,
    max_results: int = typer.Option(6, help="How many sources to gather."),
) -> None:
    """Argue the idea is bad. The Critic never sees your profile or your enthusiasm."""
    settings = _settings(*SEARCH_AND_MODEL)
    store, model, search = build_parts(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)
    idea = _require_idea(store, founder_id, title)

    agent = Critic(search=search, model=model, store=store)
    try:
        result = agent.critique(
            idea=idea,
            founder_id=founder_id,
            memory=_slice_for(store, founder_id, idea.one_liner, idea),
            max_results=max_results,
        )
    except ModelError as exc:
        _fail(exc)

    typer.echo(render_critique(result))
    _echo_kill_hint(result, idea)


@app.command()
def scout(
    founder: str = FOUNDER_OPTION,
    per_query: int = typer.Option(
        DEFAULT_PER_QUERY, help="Pages to pull per change-event query."
    ),
) -> None:
    """Sweep for windows that have opened, and surface only what is yours.

    Meant for a cron, not for a person: it runs whether or not anybody asked,
    which is the point — most windows open while you are looking elsewhere.
    Most weeks it will tell you nothing, and a silent week is the correct
    answer rather than a failed run.
    """
    settings = _settings(*SEARCH_AND_MODEL)
    store, model, search = build_parts(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)

    run = ScoutRun(
        scout=SignalScout(search=search, model=model, store=store),
        store=store,
        per_query=per_query,
    )
    try:
        result = run.run(founder_id=founder_id)
    except (SourcingError, ModelError) as exc:
        _fail(exc)

    typer.echo(render_digest(result))


@app.command()
def run(
    title: str = typer.Argument(..., help="Short name for the idea."),
    one_liner: str = typer.Option(..., "--one-liner", help="What it is, in a sentence."),
    founder: str = FOUNDER_OPTION,
    max_results: int = typer.Option(8, help="How many sources to gather per step."),
) -> None:
    """Research an idea, then argue against what the research found."""
    settings = _settings(*SEARCH_AND_MODEL)
    store, model, search = build_parts(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)

    pipeline = IdeaRun(
        researcher=MarketResearch(search=search, model=model, store=store),
        critic=Critic(search=search, model=model, store=store),
        store=store,
    )

    try:
        result = pipeline.run(
            founder_id=founder_id, title=title, one_liner=one_liner, max_results=max_results
        )
    except (ResearchError, ModelError) as exc:
        _fail(exc)

    if not result.memory_before.is_empty:
        typer.echo(result.memory_before.render())
        typer.echo("")

    typer.echo(render_dossier(result.research))
    typer.echo("")
    typer.echo(f"{result.evidence_written} findings filed as evidence for {result.idea.title}.")
    typer.echo("")
    typer.echo("─" * 60)
    typer.echo("")
    typer.echo(render_critique(result.critique))
    _echo_kill_hint(result.critique, result.idea)


def _echo_kill_hint(result, idea: Idea) -> None:
    """Offer the kill command; never run it.

    A verdict is an argument, and retiring the idea is the founder's call. The
    reason is left for them to write because the Critic's phrasing is its
    opinion, and a kill reason outlives the run that produced it.
    """
    if result.critique.verdict is not Verdict.KILL:
        return
    typer.echo("")
    typer.echo(
        f'This is the Critic\'s argument, not a decision. To act on it:\n'
        f'  founder idea kill "{idea.title}" --reason "..."'
    )


if __name__ == "__main__":  # pragma: no cover
    app()

"""CLI entry point.

The orchestrator is API-first by design (spec section 2), so this module holds
wiring and presentation only — no research logic, no memory logic. A FastAPI
entry point later builds the same objects and calls the same sessions.
"""

import os
import re
import uuid
from collections.abc import Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import typer

from founder.agents.competitor import CompetitorAgent
from founder.agents.critic import Critic
from founder.agents.execution import Execution
from founder.agents.ideation import Ideation
from founder.agents.onboarding import DEFAULT_MAX_QUESTIONS, Onboarding
from founder.agents.pitch import Pitch
from founder.agents.research import MarketResearch, ResearchError
from founder.agents.scout import SignalScout
from founder.agents.contracts import Verdict
from founder.agents.sourcing import SourcingError
from founder.agents.validation import Validation
from founder.config import ConfigError, Settings, load_settings
from founder.evals.calibration import MINIMUM_HAND_LABELS
from founder.evals.judge import Judge
from founder.evals import labels as labels_module
from founder.evals.labels import LabelBook, LabelError, Measurement
from founder.evals.rubrics import GRADED_LANE, RUBRICS, books, fingerprints, judge_fingerprint
from founder.memory.migrate import migrate as run_migrations
from founder.memory.records import Idea, IdeaStatus, RuleViolation
from founder.memory.slice import assemble
from founder.memory.store import MemoryStore, PostgresStore
from founder.models import ModelClient, ModelError
from founder.orchestrator.deck import pitch_markdown
from founder.orchestrator.pipeline import IdeaRun
from founder.orchestrator.pitch_run import PitchRun
from founder.orchestrator.progress import ProgressTracer
from founder.orchestrator.prompt import ask_founder
from founder.orchestrator.render import (
    render_calibration_status,
    render_competitor_map,
    render_critique,
    render_digest,
    render_dossier,
    render_execution,
    render_ideas,
    render_interview,
    render_pitch,
    render_profile,
    render_proposal_for_grading,
    render_proposals,
    render_slide_for_grading,
    render_validation,
)
from founder.orchestrator.scheduled import DEFAULT_PER_QUERY, ScoutRun
from founder.orchestrator.session import ResearchSession
from founder.telemetry import Tracer, build_tracer
from founder.tools.extract import TavilyExtract
from founder.tools.search import RequestsTransport, TavilySearch

app = typer.Typer(help="An agentic system that assists founders through the startup journey.")
ideas_app = typer.Typer(help="Ideas this founder has considered, and why the dead ones died.")
app.add_typer(ideas_app, name="idea")

FOUNDER_OPTION = typer.Option("me", help="Founder handle this run belongs to.")


def build(settings: Settings, tracer: Tracer | None = None) -> tuple[MemoryStore, MarketResearch]:
    """Construct the real dependency graph. Replaced wholesale in tests."""
    store = PostgresStore(settings.database_url)
    agent = MarketResearch(
        search=build_search(settings, tracer),
        model=build_model(settings, tracer),
        store=store,
    )
    return store, agent


def build_store(settings: Settings) -> MemoryStore:
    """The store alone, for commands that read memory without calling a model."""
    return PostgresStore(settings.database_url)


def build_model(settings: Settings, tracer: Tracer | None = None) -> ModelClient:
    return ModelClient(api_key=settings.meta_api_key, tracer=tracer)


def build_search(settings: Settings, tracer: Tracer | None = None) -> TavilySearch:
    return TavilySearch(
        api_key=settings.tavily_api_key, transport=RequestsTransport(), tracer=tracer
    )


def _tracer(settings: Settings) -> Tracer:
    """The tracer every command uses, wrapped so slow work announces itself.

    One place rather than ten. A spinner added at nine of the call sites is a
    spinner the tenth command silently lacks, and the tenth is always the one
    somebody is waiting on.
    """
    return ProgressTracer(build_tracer(settings))


def build_extract(settings: Settings, tracer: Tracer | None = None) -> TavilyExtract | None:
    """The page reader, or nothing when no key is configured.

    Nothing is a working answer here. Onboarding without an extractor asks the
    founder to paste what it cannot read, which is the interview this system
    had before it could read anything — worse, but not broken, and not a
    reason to refuse a founder who has no Tavily key an interview at all.
    """
    if not settings.tavily_api_key:
        return None
    return TavilyExtract(
        api_key=settings.tavily_api_key, transport=RequestsTransport(), tracer=tracer
    )


#: Every specialist takes the same three collaborators, so the wiring is
#: written once. A new specialist is a line here and a command below.
#:
#: The tracer is not a fourth collaborator: specialists never see it. It is
#: handed to the two leaves that produce observations — the model client and
#: the search tool — and reaches everything between them through context.
def build_parts(
    settings: Settings, tracer: Tracer | None = None
) -> tuple[MemoryStore, ModelClient, TavilySearch]:
    return build_store(settings), build_model(settings, tracer), build_search(settings, tracer)


@contextmanager
def _flushing(tracer: Tracer):
    """Always flush before leaving, whatever happened.

    The process is short-lived and the SDK buffers in the background, so an
    unflushed exit loses the trace. A failed run flushes too — that is the
    trace most worth having.
    """
    try:
        yield
    finally:
        tracer.flush()


@contextmanager
def _traced(tracer: Tracer, command: str, *, founder: str | None = None, **input):
    """Open the run this command is, and flush on the way out.

    For commands whose work is a single specialist call. The three commands
    with an orchestrator behind them — research, run and scout — open their own
    run span down there, where the stages are, and use ``_flushing`` instead.
    """
    with _flushing(tracer):
        with tracer.run(command, input=input or None, user_id=founder) as run:
            yield run


SEARCH_AND_MODEL = ("TAVILY_API_KEY", "META_API_KEY")

#: Defaulted to None and resolved per call rather than bound here, so the
#: corpus a command writes to is decided when it runs. Binding
#: ``DEFAULT_ROOT`` into the option at import time would make the real corpus
#: the destination for anything that forgot to pass a directory — including
#: the test suite, which would then be filing fixture text towards a gate that
#: is supposed to open on twenty human judgements.
CALIBRATION_DIR_OPTION = typer.Option(
    None, "--labels", help="Directory holding the hand-labelled corpus."
)


def _labels_root(labels_dir: Path | None) -> Path:
    return labels_dir if labels_dir is not None else labels_module.DEFAULT_ROOT


def _capture(rubric: str, outputs: Sequence[str], *, produced_by: str, root: Path) -> None:
    """Put this run's gradable output into the corpus tier 4 is waiting on.

    Twenty hand-labelled outputs per rubric is not something anybody sits down
    and writes; it is what twenty runs leave behind. So collecting is a side
    effect of ordinary use, and labelling is a separate sitting that needs no
    keys and calls no model.

    Never fatal. A corpus that cannot be written is a labelling session
    postponed; a research run lost to it would be a working command broken by
    an eval-suite chore.
    """
    if not outputs:
        return
    try:
        book = LabelBook.load(rubric, root)
        for output in outputs:
            book = book.collect(output, produced_by=produced_by)
        book.save(root)
    except OSError as exc:
        typer.echo(f"\n(not collected for tier-4 labelling: {exc})")
        return

    if waiting := len(book.unlabelled):
        typer.echo("")
        typer.echo(
            f"Collected for tier-4 labelling — {waiting} output(s) waiting. "
            f"`founder label {rubric}`"
        )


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
    _interview(founder, max_questions)


def _interview(founder: str, max_questions: int) -> None:
    """Run the interview. Shared with ``reset --onboard``.

    Starting over is one intention, and a founder who has just wiped their
    memory should not have to know the name of the next command.
    """
    settings = _settings("META_API_KEY")
    store = build_store(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)

    tracer = _tracer(settings)
    agent = Onboarding(
        model=build_model(settings, tracer),
        store=store,
        max_questions=max_questions,
        extractor=build_extract(settings, tracer),
    )

    with _traced(tracer, "founder onboard", founder=founder):
        try:
            result = agent.run(founder_id=founder_id, ask=ask_founder)
        except ModelError as exc:
            typer.echo(f"\nInterview failed: {exc}")
            raise typer.Exit(code=1)

    if not result.questions_asked:
        # Resume means a run can find nothing left to ask. An empty result
        # printed here reads as a command that broke rather than an interview
        # that finished, so it is said outright.
        typer.echo("")
        typer.echo(f"Every opening question is already answered for '{founder}'.")
        typer.echo("`founder profile` shows what that came to; `founder reset` starts over.")
        return

    typer.echo("")
    typer.echo(render_interview(result))
    typer.echo("")
    typer.echo(
        "`founder profile` shows everything known; `founder onboard` picks up "
        "at the first question you have not answered."
    )


@app.command()
def reset(
    founder: str = FOUNDER_OPTION,
    yes: bool = typer.Option(False, "--yes", help="Skip the confirmation. For scripts."),
    onboard_after: bool = typer.Option(
        False, "--onboard", help="Start the interview again once the slate is clean."
    ),
    max_questions: int = typer.Option(
        DEFAULT_MAX_QUESTIONS, help="Ceiling on the interview, when --onboard is given."
    ),
) -> None:
    """Delete everything stored about a founder, so the interview can start over."""
    # The key is required only when the interview follows: deleting rows calls
    # no model, and a founder cleaning up should not be blocked by a missing
    # provider key.
    settings = _settings(*(["META_API_KEY"] if onboard_after else []))
    store = build_store(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)

    counts = store.memory_counts(founder_id)
    if not counts.total():
        typer.echo(f"Founder '{founder}' has nothing to reset.")
        if onboard_after:
            _interview(founder, max_questions)
        return

    typer.echo(f"Resetting founder '{founder}' deletes:")
    for line in counts.lines():
        typer.echo(f"  {line}")
    typer.echo("")

    if not yes:
        # The handle, not y/N. A yes/no prompt on a destructive command is
        # answered reflexively; typing the handle back requires having read
        # which founder is about to go, and the handle is a flag with a
        # default that a founder may not have noticed they were relying on.
        typer.echo("This cannot be undone.")
        typed = typer.prompt("Type the founder handle to confirm", default="", show_default=False)
        if typed.strip() != founder:
            typer.echo("Handle did not match. Nothing was deleted.")
            raise typer.Exit(code=1)

    removed = store.delete_founder(founder_id)
    typer.echo(f"Deleted {removed.total()} rows. Founder '{founder}' is now unknown to the system.")

    if onboard_after:
        _interview(founder, max_questions)
    else:
        typer.echo("`founder onboard` starts the interview again.")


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

    tracer = _tracer(settings)
    store, agent = build(settings, tracer)
    founder_id: uuid.UUID = store.ensure_founder(founder)
    session = ResearchSession(agent=agent, store=store, tracer=tracer)

    with _flushing(tracer):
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
    labels_dir: Path | None = CALIBRATION_DIR_OPTION,
) -> None:
    """Propose ideas grounded in your edge and in pain someone actually reported."""
    settings = _settings(*SEARCH_AND_MODEL)
    tracer = _tracer(settings)
    store, model, search = build_parts(settings, tracer)
    founder_id: uuid.UUID = store.ensure_founder(founder)

    agent = Ideation(search=search, model=model, store=store)
    memory = _slice_for(store, founder_id, about or "new ideas")

    with _traced(tracer, "founder ideate", founder=founder, about=about):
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

    # One entry per proposal, not one per run: the rubric asks whether *this*
    # proposal is specific to the founder, and a label covering three of them
    # is not comparable against a judge that graded each on its own.
    _capture(
        "idea_non_genericity",
        [render_proposal_for_grading(proposal) for proposal in result.report.proposals],
        produced_by="founder ideate",
        root=_labels_root(labels_dir),
    )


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
    tracer = _tracer(settings)
    store, model, search = build_parts(settings, tracer)
    founder_id: uuid.UUID = store.ensure_founder(founder)
    idea = _require_idea(store, founder_id, title)

    agent = CompetitorAgent(search=search, model=model, store=store)
    with _traced(
        tracer, "founder compete", founder=founder, title=title, broaden=broaden
    ):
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
    tracer = _tracer(settings)
    store = build_store(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)
    idea = _require_idea(store, founder_id, title)

    with _traced(tracer, "founder validate", founder=founder, title=title):
        try:
            result = Validation(model=build_model(settings, tracer)).plan(
                idea=idea,
                founder_id=founder_id,
                memory=_slice_for(store, founder_id, idea.one_liner, idea),
            )
        except ModelError as exc:
            _fail(exc)

        # Stored at plan time, which is the point: the bar is set by a founder
        # who is not yet invested in the result. Spec section 4.4.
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
    tracer = _tracer(settings)
    store = build_store(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)
    idea = _require_idea(store, founder_id, title)

    with _traced(tracer, "founder plan", founder=founder, title=title):
        try:
            result = Execution(model=build_model(settings, tracer)).plan(
                idea=idea,
                founder_id=founder_id,
                memory=_slice_for(store, founder_id, idea.one_liner, idea),
            )
        except ModelError as exc:
            _fail(exc)

    typer.echo(render_execution(result))


@app.command()
def pitch(
    title: str = typer.Argument(..., help="Which kept idea to build the argument for."),
    founder: str = FOUNDER_OPTION,
    out: Path | None = typer.Option(
        None, "--out", help="Where to write the deck. Defaults to pitch-<slug>.md here."
    ),
    max_results: int = typer.Option(8, help="How many sources to gather per query."),
    labels_dir: Path | None = CALIBRATION_DIR_OPTION,
) -> None:
    """Assemble the investor argument, with evidence and guesswork kept apart."""
    settings = _settings(*SEARCH_AND_MODEL)
    tracer = _tracer(settings)
    store, model, search = build_parts(settings, tracer)
    founder_id: uuid.UUID = store.ensure_founder(founder)
    # Before any work starts. A deck is for something the founder kept, and
    # `founder idea add` is the act of keeping it.
    idea = _require_idea(store, founder_id, title)

    run = PitchRun(
        researcher=MarketResearch(search=search, model=model, store=store),
        competitor=CompetitorAgent(search=search, model=model, store=store),
        executor=Execution(model=model),
        pitch=Pitch(model=model),
        store=store,
        tracer=tracer,
    )

    try:
        result = run.run(founder_id=founder_id, idea=idea, max_results=max_results)
    except (SourcingError, ModelError) as exc:
        _fail(exc)

    typer.echo(render_pitch(result.pitch))

    destination = out or Path(f"pitch-{_slug(idea.title)}.md")
    destination.write_text(pitch_markdown(result.pitch.deck), encoding="utf-8")
    typer.echo("")
    typer.echo(f"Written to {destination}.")

    # One entry per slide, not one per deck: the rubric asks whether *this*
    # slide keeps what it knows apart from what it assumes, and a label
    # covering eleven of them is not comparable against a judge that graded
    # each on its own.
    _capture(
        "pitch_honesty",
        [render_slide_for_grading(slide) for slide in result.pitch.deck.slides],
        produced_by="founder pitch",
        root=_labels_root(labels_dir),
    )


def _slug(title: str) -> str:
    """A filename from a title. Lowercase, hyphens, nothing exotic.

    Falls back to "idea" rather than to an empty name: a title of nothing but
    punctuation would otherwise produce ``pitch-.md``, which is a file the
    founder has to guess the meaning of.
    """
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "idea"


@app.command()
def critique(
    title: str = typer.Argument(..., help="Which idea to argue against."),
    founder: str = FOUNDER_OPTION,
    max_results: int = typer.Option(6, help="How many sources to gather."),
    labels_dir: Path | None = CALIBRATION_DIR_OPTION,
) -> None:
    """Argue the idea is bad. The Critic never sees your profile or your enthusiasm."""
    settings = _settings(*SEARCH_AND_MODEL)
    tracer = _tracer(settings)
    store, model, search = build_parts(settings, tracer)
    founder_id: uuid.UUID = store.ensure_founder(founder)
    idea = _require_idea(store, founder_id, title)

    agent = Critic(search=search, model=model, store=store)
    with _traced(tracer, "founder critique", founder=founder, title=title) as span:
        try:
            result = agent.critique(
                idea=idea,
                founder_id=founder_id,
                memory=_slice_for(store, founder_id, idea.one_liner, idea),
                max_results=max_results,
            )
        except ModelError as exc:
            _fail(exc)
        span.update(output={"verdict": result.critique.verdict.value})

    typer.echo(render_critique(result))
    _echo_kill_hint(result, idea)

    # The whole critique, unlike Ideation's proposals: the rubric asks whether
    # the flaws follow from this idea's own mechanics, and a single flaw read
    # apart from the ones beside it cannot answer that.
    _capture(
        "critique_substance",
        [render_critique(result)],
        produced_by="founder critique",
        root=_labels_root(labels_dir),
    )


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
    tracer = _tracer(settings)
    store, model, search = build_parts(settings, tracer)
    founder_id: uuid.UUID = store.ensure_founder(founder)

    run = ScoutRun(
        scout=SignalScout(search=search, model=model, store=store),
        store=store,
        per_query=per_query,
        tracer=tracer,
    )
    with _flushing(tracer):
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
    tracer = _tracer(settings)
    store, model, search = build_parts(settings, tracer)
    founder_id: uuid.UUID = store.ensure_founder(founder)

    pipeline = IdeaRun(
        researcher=MarketResearch(search=search, model=model, store=store),
        critic=Critic(search=search, model=model, store=store),
        store=store,
        tracer=tracer,
    )

    with _flushing(tracer):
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


def _require_rubric(name: str):
    """Find a rubric by name, or exit naming the ones that exist.

    Labels filed under a misspelled rubric would sit in a file nothing reads,
    and the judge would look uncalibrated forever with no sign of why.
    """
    rubric = RUBRICS.get(name)
    if rubric is None:
        typer.echo(f"No rubric called {name!r}. There are: {', '.join(sorted(RUBRICS))}.")
        raise typer.Exit(code=1)
    return rubric


@app.command()
def label(
    rubric_name: str = typer.Argument(..., metavar="RUBRIC", help="Which rubric to label for."),
    limit: int = typer.Option(0, help="Stop after this many. 0 labels everything waiting."),
    labels_dir: Path | None = CALIBRATION_DIR_OPTION,
) -> None:
    """Hand-label collected outputs, so tier 4 can eventually report a number.

    No model runs and no key is needed: this is a person reading outputs and
    saying what they are. Every answer is written before the next question is
    asked, so stopping at the fourth output keeps the first three — the same
    bargain the onboarding interview strikes, because a sitting that must be
    finished or wasted is a sitting nobody starts.
    """
    rubric = _require_rubric(rubric_name)
    root = _labels_root(labels_dir)
    book = LabelBook.load(rubric.name, root)

    waiting = book.unlabelled[: limit or None]
    if not waiting:
        typer.echo(
            f"Nothing waiting for {rubric.name}. "
            f"Outputs are collected by the commands that produce them — "
            f"`founder ideate` and `founder critique`."
        )
        return

    typer.echo(rubric.question)
    typer.echo("")
    for label_option in rubric.labels:
        typer.echo(f"  {label_option.value} — {label_option.meaning}")
    typer.echo("")
    typer.echo("Choose the label that fits, not the kind one. Ctrl-D stops and keeps what is filed.")

    filed = 0
    for position, entry in enumerate(waiting, start=1):
        typer.echo("")
        typer.echo("─" * 60)
        typer.echo(entry.output)
        typer.echo("─" * 60)
        try:
            answer = typer.prompt(
                f"[{position}/{len(waiting)}] {'/'.join(rubric.values)}", prompt_suffix=" "
            )
        except (typer.Abort, EOFError):
            # Ctrl-C or Ctrl-D. Everything answered so far is already on disk.
            typer.echo("")
            break

        try:
            book = book.label(entry.output, answer.strip(), scale=rubric.values)
        except LabelError as exc:
            # The output stays in the queue and the session moves on. Looping
            # until a valid answer arrives would trap anyone who cannot decide
            # between two labels, and undecided is a real state — the entry is
            # still there next time.
            typer.echo(f"  skipped: {exc}")
            continue

        book.save(root)
        filed += 1

    typer.echo("")
    typer.echo(
        f"{filed} filed; {len(book.labelled)} of {MINIMUM_HAND_LABELS} needed for {rubric.name}."
    )
    if len(book.labelled) >= MINIMUM_HAND_LABELS:
        typer.echo(f"Enough to measure: `founder calibrate {rubric.name}`.")


@app.command()
def calibrate(
    rubric_name: str = typer.Argument(..., metavar="RUBRIC", help="Which rubric to measure."),
    labels_dir: Path | None = CALIBRATION_DIR_OPTION,
) -> None:
    """Run the judge over the hand-labelled corpus and record how often it agreed.

    Costs one model call per labelled output, which is why it is a command
    rather than something that happens on every score. The result is stored
    with a fingerprint of the judge behind it, so editing the rubric or moving
    the model retires the number instead of silently keeping it.
    """
    # The corpus is checked before the key is demanded: a misspelled rubric
    # and an unlabelled one both end this command without a model call, and
    # being asked for a key first hides which of the two went wrong.
    rubric = _require_rubric(rubric_name)
    root = _labels_root(labels_dir)
    book = LabelBook.load(rubric.name, root)

    if not book.samples:
        typer.echo(
            f"No hand labels for {rubric.name} yet, and there is nothing to measure without "
            f"them. `founder label {rubric.name}`"
        )
        raise typer.Exit(code=1)

    settings = _settings("META_API_KEY")
    graded_lane = GRADED_LANE[rubric.name]
    tracer = _tracer(settings)
    judge = Judge(model=build_model(settings, tracer))
    with _traced(tracer, "founder calibrate", rubric=rubric.name, samples=len(book.samples)):
        try:
            calibration = judge.calibrate(rubric, book.samples, graded_lane=graded_lane)
        except ModelError as exc:
            _fail(exc)

    book.measured(
        Measurement(
            pairs=calibration.pairs,
            judge=judge_fingerprint(rubric, graded_lane),
            measured_at=datetime.now(timezone.utc),
        )
    ).save(root)

    typer.echo(
        f"{rubric.name}: the judge agreed with a human on "
        f"{len(calibration.pairs) - len(calibration.disagreements)} of {len(calibration.pairs)} "
        f"outputs ({calibration.agreement:.0%})."
    )
    if calibration.is_trusted:
        typer.echo("Trusted: tier-4 scores for this rubric now report a number.")
    else:
        typer.echo(f"Not trusted — it {calibration.why_untrusted()}.")

    if calibration.disagreements:
        typer.echo("")
        typer.echo("WHERE IT DISAGREED (human, then judge) — this is what the wording gets fixed from")
        for hand, judged in calibration.disagreements:
            typer.echo(f"  you said {hand}, it said {judged}")


@app.command()
def calibration(labels_dir: Path | None = CALIBRATION_DIR_OPTION) -> None:
    """Show how far each rubric is from being allowed to report a number.

    Reads files only — no model, no database — so it answers "how much
    labelling is left" without costing anything to ask.
    """
    typer.echo(render_calibration_status(books(_labels_root(labels_dir)), fingerprints()))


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

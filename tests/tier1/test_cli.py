import uuid

import pytest
from typer.testing import CliRunner

from founder.agents.contracts import Citation, Finding, MarketSize, ResearchDossier, Source
from founder.agents.research import ResearchError, ResearchResult
from founder.config import Settings
from founder.agents.onboarding import OPENING_QUESTIONS, Extraction, ExtractedFact
from founder.memory.records import FactKind, Role
from founder.memory.store import InMemoryStore
from founder.orchestrator import cli
from founder.orchestrator.progress import ProgressTracer
from founder.telemetry.null import NullTracer
from founder.tools.extract import TavilyExtract

pytestmark = pytest.mark.tier1

runner = CliRunner()


def a_dossier() -> ResearchDossier:
    source = Source(id=uuid.uuid4(), url="https://example.com/a", fetched_at=__import__("datetime").datetime.now())
    return ResearchDossier(
        findings=[
            Finding(
                claim="clinics spend about $1,200 a year",
                citations=[Citation(source_id=source.id, quote="spend roughly $1,200")],
            )
        ],
        sources=[source],
        confidence=0.6,
        market_size=MarketSize(low=1e8, high=4e8, uncertainty="no public spend data"),
        incumbents=["Dentrix"],
        why_now="cloud migration",
        risks=["lock-in"],
    )


class FixedExtraction:
    """Stands in for the model during an interview."""

    def structured(self, **kwargs):
        return Extraction(
            facts=[
                ExtractedFact(
                    kind=FactKind.SKILL,
                    value="shipped a payments integration for 200 dental clinics",
                    evidence_span="shipped a payments integration for 200 dental clinics",
                    inferred=False,
                    confidence=0.9,
                    expires_in_days=None,
                )
            ]
        )


class StubAgent:
    def __init__(self, result=None, error: Exception | None = None):
        self._result = result
        self._error = error
        self.calls: list[dict] = []

    def research(self, *, topic: str, founder_id: uuid.UUID, max_results: int = 8, memory=None):
        self.calls.append(
            {
                "topic": topic,
                "founder_id": founder_id,
                "max_results": max_results,
                "memory": memory,
            }
        )
        if self._error:
            raise self._error
        return self._result


@pytest.fixture
def wire(monkeypatch):
    """Replace the real wiring so the CLI runs with no network or database."""

    def _wire(agent: StubAgent, store: InMemoryStore | None = None, settings_error: Exception | None = None):
        store = store or InMemoryStore()

        def build(settings: Settings, tracer=None):
            return store, agent

        def load(env):
            if settings_error:
                raise settings_error
            return Settings(database_url="postgresql:///x", tavily_api_key="k", meta_api_key="m")

        monkeypatch.setattr(cli, "build", build)
        monkeypatch.setattr(cli, "build_store", lambda settings: store)
        monkeypatch.setattr(cli, "load_settings", load)
        # No page reader: these tests are about the CLI's wiring, and a tier-1
        # test that reaches api.tavily.com is a tier-1 test in name only.
        # Onboarding degrades to asking the founder to paste, which is the
        # behaviour a founder with no key gets anyway.
        monkeypatch.setattr(cli, "build_extract", lambda settings, tracer=None: None)
        return store

    return _wire


def test_research_prints_the_dossier(wire):
    wire(StubAgent(ResearchResult(dossier=a_dossier())))

    result = runner.invoke(cli.app, ["research", "dental software"])

    assert result.exit_code == 0
    assert "clinics spend about $1,200 a year" in result.stdout


def test_the_topic_reaches_the_agent(wire):
    agent = StubAgent(ResearchResult(dossier=a_dossier()))
    wire(agent)

    runner.invoke(cli.app, ["research", "dental software"])

    assert agent.calls[0]["topic"] == "dental software"


def test_the_founder_handle_selects_which_founder_the_run_belongs_to(wire):
    # Multi-tenancy is present from the first migration; the CLI is where a
    # handle becomes the founder_id every write is scoped by.
    agent = StubAgent(ResearchResult(dossier=a_dossier()))
    store = wire(agent)

    runner.invoke(cli.app, ["research", "topic", "--founder", "ada"])

    assert agent.calls[0]["founder_id"] == store.ensure_founder("ada")


def test_a_research_failure_is_reported_as_a_message_not_a_traceback(wire):
    # A stack trace tells the founder nothing about why a run found nothing.
    wire(StubAgent(error=ResearchError("search returned no sources for 'x'")))

    result = runner.invoke(cli.app, ["research", "x"])

    assert result.exit_code == 1
    assert "no sources" in result.stdout
    assert "Traceback" not in result.stdout


def test_missing_configuration_fails_before_any_work_with_a_named_variable(wire):
    from founder.config import ConfigError

    wire(StubAgent(), settings_error=ConfigError("missing required configuration: TAVILY_API_KEY"))

    result = runner.invoke(cli.app, ["research", "x"])

    assert result.exit_code == 1
    assert "TAVILY_API_KEY" in result.stdout


def test_a_command_that_calls_a_model_refuses_without_the_provider_key(monkeypatch):
    # The key is optional to load, because tiers 1-3 never call a model. A
    # command that does call one must still fail at startup with the variable
    # named, rather than several seconds later inside the provider SDK.
    agent = StubAgent(ResearchResult(dossier=a_dossier()))
    monkeypatch.setattr(cli, "build", lambda settings, tracer=None: (InMemoryStore(), agent))
    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda env: Settings(database_url="postgresql:///x", tavily_api_key="k"),
    )

    result = runner.invoke(cli.app, ["research", "x"])

    assert result.exit_code == 1
    assert "META_API_KEY" in result.stdout
    assert agent.calls == []


def test_max_results_is_passed_through(wire):
    agent = StubAgent(ResearchResult(dossier=a_dossier()))
    wire(agent)

    runner.invoke(cli.app, ["research", "x", "--max-results", "3"])

    assert agent.calls[0]["max_results"] == 3


def test_a_run_that_discarded_claims_still_exits_zero(wire):
    # Discards are information, not failure: the dossier that survived is
    # still worth reading.
    discarded = a_dossier().findings
    wire(StubAgent(ResearchResult(dossier=a_dossier(), discarded=discarded)))

    result = runner.invoke(cli.app, ["research", "x"])

    assert result.exit_code == 0
    assert "DISCARDED" in result.stdout


# -- memory commands -------------------------------------------------------


def test_research_shows_what_memory_contributed(wire):
    # A founder cannot tell whether an answer used what they told the system
    # unless the system shows its working.
    agent = StubAgent(ResearchResult(dossier=a_dossier()))
    store = wire(agent)
    founder_id = store.ensure_founder("me")
    store.save_profile_fact(
        founder_id=founder_id,
        kind=FactKind.NETWORK,
        value="knows 30 dental practice owners",
        confidence=0.9,
        source="stated_by_founder",
    )

    result = runner.invoke(cli.app, ["research", "dental billing"])

    assert "knows 30 dental practice owners" in result.stdout
    assert "knows 30 dental practice owners" in agent.calls[0]["memory"].render()


def test_research_can_file_its_findings_against_an_idea(wire):
    agent = StubAgent(ResearchResult(dossier=a_dossier()))
    store = wire(agent)

    result = runner.invoke(
        cli.app, ["research", "dental billing", "--idea", "Dental billing autopilot"]
    )

    assert result.exit_code == 0
    assert "filed as evidence" in result.stdout
    idea = store.ideas(store.ensure_founder("me"))[0]
    assert len(store.evidence(idea.id)) == 1


def test_profile_of_an_unknown_founder_says_how_to_start(wire):
    wire(StubAgent())

    result = runner.invoke(cli.app, ["profile"])

    assert result.exit_code == 0
    assert "founder onboard" in result.stdout


def test_profile_prints_provenance_alongside_each_fact(wire):
    # The founder is the only person who can catch an inference that has
    # drifted into being treated as something they said.
    store = wire(StubAgent())
    store.save_profile_fact(
        founder_id=store.ensure_founder("me"),
        kind=FactKind.SKILL,
        value="shipped a payments integration",
        confidence=0.7,
        source="inferred:onboarding",
    )

    result = runner.invoke(cli.app, ["profile"])

    assert "shipped a payments integration" in result.stdout
    assert "inferred:onboarding" in result.stdout


def test_an_idea_can_be_recorded_and_listed(wire):
    wire(StubAgent())

    runner.invoke(cli.app, ["idea", "add", "Dental billing", "--one-liner", "Chase unpaid claims"])
    result = runner.invoke(cli.app, ["idea", "list"])

    assert "Dental billing" in result.stdout
    assert "exploring" in result.stdout


def test_killing_an_idea_records_the_reason_it_died(wire):
    wire(StubAgent())
    runner.invoke(cli.app, ["idea", "add", "Yet another CRM", "--one-liner", "A CRM, again"])

    runner.invoke(
        cli.app, ["idea", "kill", "Yet another CRM", "--reason", "four incumbents give it away"]
    )
    result = runner.invoke(cli.app, ["idea", "list"])

    assert "killed: four incumbents give it away" in result.stdout


def test_killing_an_idea_that_does_not_exist_says_so(wire):
    wire(StubAgent())

    result = runner.invoke(cli.app, ["idea", "kill", "Nothing", "--reason", "n/a"])

    assert result.exit_code == 1
    assert "No idea called" in result.stdout


def test_the_interview_stores_what_the_founder_says(wire, monkeypatch):
    store = wire(StubAgent())
    monkeypatch.setattr(cli, "build_model", lambda settings, tracer=None: FixedExtraction())

    result = runner.invoke(
        cli.app,
        ["onboard", "--max-questions", "2"],
        # Question one collects links; question two is the one the model mines.
        input="https://github.com/me\nI shipped a payments integration for 200 dental clinics\n",
    )

    assert result.exit_code == 0
    assert "LEARNED" in result.stdout
    assert store.profile_facts(store.ensure_founder("me"))


def test_the_interview_needs_the_provider_key_before_it_asks_anything(monkeypatch):
    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda env: Settings(database_url="postgresql:///x", tavily_api_key="k"),
    )

    result = runner.invoke(cli.app, ["onboard"])

    assert result.exit_code == 1
    assert "META_API_KEY" in result.stdout


# -- reset -----------------------------------------------------------------


def a_founder_with_memory(store: InMemoryStore, handle: str = "me"):
    founder = store.ensure_founder(handle)
    store.save_profile_fact(
        founder_id=founder,
        kind=FactKind.SKILL,
        value="ships production Python daily",
        confidence=0.9,
        source="stated_by_founder",
    )
    store.save_idea(founder_id=founder, title="Dental billing", one_liner="Chase unpaid claims")
    return founder


def test_reset_says_what_it_is_about_to_destroy(wire):
    store = wire(StubAgent())
    a_founder_with_memory(store)

    result = runner.invoke(cli.app, ["reset"], input="me\n")

    assert result.exit_code == 0
    assert "1 profile facts" in result.stdout
    assert "1 ideas" in result.stdout


def test_reset_deletes_only_when_the_handle_is_typed_back(wire):
    # A y/N prompt on a destructive command is answered reflexively. Typing
    # the handle requires having read which founder is about to be deleted,
    # which is the mistake worth preventing when the handle is a defaulted flag.
    store = wire(StubAgent())
    founder = a_founder_with_memory(store)

    result = runner.invoke(cli.app, ["reset"], input="yes\n")

    assert result.exit_code == 1
    assert store.profile_facts(founder)


def test_a_confirmed_reset_leaves_the_founder_with_nothing(wire):
    store = wire(StubAgent())
    a_founder_with_memory(store)

    result = runner.invoke(cli.app, ["reset"], input="me\n")

    assert result.exit_code == 0
    assert store.profile_facts(store.ensure_founder("me")) == []


def test_reset_yes_does_not_stop_to_ask(wire):
    store = wire(StubAgent())
    a_founder_with_memory(store)

    result = runner.invoke(cli.app, ["reset", "--yes"])

    assert result.exit_code == 0
    assert store.profile_facts(store.ensure_founder("me")) == []


def test_resetting_a_founder_with_nothing_stored_is_not_an_error(wire):
    # So a script may call it unconditionally.
    wire(StubAgent())

    result = runner.invoke(cli.app, ["reset", "--yes"])

    assert result.exit_code == 0
    assert "nothing to reset" in result.stdout.lower()


def test_reset_wipes_only_the_founder_it_was_asked_about(wire):
    store = wire(StubAgent())
    bystander = a_founder_with_memory(store, "someone-else")
    a_founder_with_memory(store)

    runner.invoke(cli.app, ["reset", "--yes"])

    assert len(store.profile_facts(bystander)) == 1


def test_reset_onboard_starts_the_interview_on_the_clean_slate(wire, monkeypatch):
    # Starting over is one intention, and should not be two commands.
    store = wire(StubAgent())
    a_founder_with_memory(store)
    monkeypatch.setattr(cli, "build_model", lambda settings, tracer=None: FixedExtraction())

    result = runner.invoke(
        cli.app,
        ["reset", "--yes", "--onboard", "--max-questions", "2"],
        input="https://github.com/me\nI shipped a payments integration\n",
    )

    assert result.exit_code == 0
    values = [fact.value for fact in store.profile_facts(store.ensure_founder("me"))]
    assert "ships production Python daily" not in values
    assert "https://github.com/me" in values


def test_no_tavily_key_means_no_page_reader_rather_than_no_interview():
    # The interview must still run for a founder who has not configured
    # Tavily. It asks them to paste what it cannot read.
    settings = Settings(database_url="postgresql:///x", meta_api_key="m")

    assert cli.build_extract(settings) is None


def test_a_tavily_key_gets_a_page_reader():
    settings = Settings(database_url="postgresql:///x", meta_api_key="m", tavily_api_key="k")

    assert isinstance(cli.build_extract(settings), TavilyExtract)


def test_a_founder_who_has_answered_everything_is_told_so_rather_than_shown_nothing(
    wire, monkeypatch
):
    # Resume means a second run can have nothing to ask. Printing an empty
    # result reads as a broken command; saying so reads as a finished one.
    store = wire(StubAgent())
    monkeypatch.setattr(cli, "build_model", lambda settings, tracer=None: FixedExtraction())
    founder_id = store.ensure_founder("me")
    for _, question in OPENING_QUESTIONS:
        store.append_turn(
            founder_id=founder_id, role=Role.AGENT, body=question, agent="onboarding"
        )

    result = runner.invoke(cli.app, ["onboard"])

    assert result.exit_code == 0
    assert "already answered" in result.stdout
    assert "founder reset" in result.stdout


def test_an_interview_that_stopped_early_says_how_to_pick_it_up(wire, monkeypatch):
    # The founder pressed Ctrl+Z. What they need to read is how to come back,
    # not that the interview "added to" a profile they have not finished.
    wire(StubAgent())
    monkeypatch.setattr(cli, "build_model", lambda settings, tracer=None: FixedExtraction())

    result = runner.invoke(
        cli.app,
        ["onboard", "--max-questions", "2"],
        input="https://github.com/me\nI shipped a payments integration\n",
    )

    assert "founder onboard" in result.stdout
    assert "picks up" in result.stdout


def test_every_command_builds_a_tracer_that_reports_progress():
    # Ten commands build a tracer, and a spinner added at nine of them is a
    # spinner someone has to remember. `_tracer` is the one place it is
    # decided, so this asserts the decision rather than each call site.
    settings = Settings(database_url="postgresql:///x", meta_api_key="m")

    assert isinstance(cli._tracer(settings), ProgressTracer)


def test_the_progress_tracer_wraps_the_real_one_rather_than_replacing_it():
    settings = Settings(database_url="postgresql:///x", meta_api_key="m")

    tracer = cli._tracer(settings)

    assert isinstance(tracer._inner, NullTracer)

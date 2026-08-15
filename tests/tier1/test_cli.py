import uuid

import pytest
from typer.testing import CliRunner

from founder.agents.contracts import Citation, Finding, MarketSize, ResearchDossier, Source
from founder.agents.research import ResearchError, ResearchResult
from founder.config import Settings
from founder.memory.store import InMemoryStore
from founder.orchestrator import cli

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


class StubAgent:
    def __init__(self, result=None, error: Exception | None = None):
        self._result = result
        self._error = error
        self.calls: list[dict] = []

    def research(self, *, topic: str, founder_id: uuid.UUID, max_results: int = 8):
        self.calls.append({"topic": topic, "founder_id": founder_id, "max_results": max_results})
        if self._error:
            raise self._error
        return self._result


@pytest.fixture
def wire(monkeypatch):
    """Replace the real wiring so the CLI runs with no network or database."""

    def _wire(agent: StubAgent, store: InMemoryStore | None = None, settings_error: Exception | None = None):
        store = store or InMemoryStore()

        def build(settings: Settings):
            return store, agent

        def load(env):
            if settings_error:
                raise settings_error
            return Settings(tavily_api_key="k", database_url="postgresql:///x", llama_api_key="m")

        monkeypatch.setattr(cli, "build", build)
        monkeypatch.setattr(cli, "load_settings", load)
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
    monkeypatch.setattr(cli, "build", lambda settings: (InMemoryStore(), agent))
    monkeypatch.setattr(
        cli,
        "load_settings",
        lambda env: Settings(tavily_api_key="k", database_url="postgresql:///x"),
    )

    result = runner.invoke(cli.app, ["research", "x"])

    assert result.exit_code == 1
    assert "LLAMA_API_KEY" in result.stdout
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

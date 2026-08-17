import uuid
from datetime import date, datetime, timezone

import pytest
from typer.testing import CliRunner

from founder.agents.competitor import CompetitorResult
from founder.agents.contracts import (
    Citation,
    Competitor,
    CompetitorMap,
    Critique,
    ExecutionPlan,
    Finding,
    FoundersEdge,
    IdeaProposal,
    IdeaProposals,
    MarketSize,
    MvpScope,
    NextAction,
    ResearchDossier,
    Source,
    ValidationPlan,
    ValidationTest,
    Verdict,
)
from founder.agents.critic import CritiqueResult
from founder.agents.evidence import EvidenceScore
from founder.agents.execution import ExecutionResult
from founder.agents.ideation import IdeationResult
from founder.agents.research import ResearchResult
from founder.agents.validation import ValidationResult
from founder.config import Settings
from founder.memory.store import InMemoryStore
from founder.orchestrator import cli

pytestmark = pytest.mark.tier1

runner = CliRunner()


def a_source() -> Source:
    return Source(id=uuid.uuid4(), url="https://example.com/a", fetched_at=datetime.now(timezone.utc))


@pytest.fixture
def wire(monkeypatch):
    """Replace the real wiring so the CLI runs with no network or database."""

    def _wire(store: InMemoryStore | None = None) -> InMemoryStore:
        store = store or InMemoryStore()
        monkeypatch.setattr(cli, "build_store", lambda settings: store)
        # The tracer argument is accepted and ignored: these stubs stand in for
        # the leaves that would have produced observations.
        monkeypatch.setattr(cli, "build_model", lambda settings, tracer=None: object())
        monkeypatch.setattr(cli, "build_search", lambda settings, tracer=None: object())
        monkeypatch.setattr(
            cli, "build_parts", lambda settings, tracer=None: (store, object(), object())
        )
        monkeypatch.setattr(
            cli,
            "load_settings",
            lambda env: Settings(
                database_url="postgresql:///x", tavily_api_key="k", meta_api_key="m"
            ),
        )
        return store

    return _wire


def stub(monkeypatch, name: str, result):
    """Point a CLI-constructed agent class at a fixed result."""

    class Stub:
        def __init__(self, **kwargs):
            pass

        def __getattr__(self, _):
            return lambda **kwargs: result

    monkeypatch.setattr(cli, name, Stub)


def an_idea(store: InMemoryStore, founder_id: uuid.UUID, title: str = "ClinicBook"):
    return store.save_idea(
        founder_id=founder_id, title=title, one_liner="booking software for dental clinics"
    )


# -- ideate -----------------------------------------------------------------


def a_proposal_result() -> IdeationResult:
    source = a_source()
    return IdeationResult(
        report=IdeaProposals(
            findings=[],
            sources=[source],
            confidence=0.6,
            proposals=[
                IdeaProposal(
                    title="Recall autopilot",
                    one_liner="automated recall scheduling",
                    pain_evidence=Citation(source_id=source.id, quote="no-shows cost thousands"),
                    why_this_founder=FoundersEdge(
                        fact_id=uuid.uuid4(),
                        fact_value="shipped payments for 200 dental clinics",
                        why="you already sell into these practices",
                    ),
                    why_now="practices are cutting front-desk headcount",
                    first_customer="the practice managers from the payments rollout",
                )
            ],
        )
    )


def test_ideate_prints_the_proposal_with_the_fact_it_rests_on(wire, monkeypatch):
    wire()
    stub(monkeypatch, "Ideation", a_proposal_result())

    result = runner.invoke(cli.app, ["ideate"])

    assert result.exit_code == 0
    assert "Recall autopilot" in result.stdout
    assert "shipped payments for 200 dental clinics" in result.stdout


def test_ideate_prints_questions_when_there_is_nothing_to_ground_an_idea_in(wire, monkeypatch):
    wire()
    stub(
        monkeypatch,
        "Ideation",
        IdeationResult(
            report=IdeaProposals(
                findings=[],
                sources=[],
                confidence=0.0,
                questions=["What have you actually built or shipped?"],
            )
        ),
    )

    result = runner.invoke(cli.app, ["ideate"])

    assert result.exit_code == 0
    assert "BEFORE I CAN PROPOSE ANYTHING SPECIFIC" in result.stdout
    assert "What have you actually built" in result.stdout


# -- commands that need an existing idea ------------------------------------


@pytest.mark.parametrize("command", ["compete", "validate", "plan", "critique"])
def test_a_command_naming_an_unknown_idea_says_how_to_list_them(wire, command):
    wire()

    result = runner.invoke(cli.app, [command, "Nonexistent"])

    assert result.exit_code == 1
    assert "founder idea list" in result.stdout
    assert "Traceback" not in result.stdout


def test_an_idea_is_matched_case_insensitively(wire, monkeypatch):
    # A founder typing their own idea's name back is not taking dictation.
    store = wire()
    an_idea(store, store.ensure_founder("me"))
    stub(monkeypatch, "Execution", an_execution_result())

    result = runner.invoke(cli.app, ["plan", "clinicbook"])

    assert result.exit_code == 0


# -- compete ----------------------------------------------------------------


def a_competitor_result(*, under_searched: bool = False) -> CompetitorResult:
    source = a_source()
    competitors = (
        []
        if under_searched
        else [
            Competitor(
                name="Dentrix",
                what_they_do="practice management suite",
                pricing="$400/month",
                citation=Citation(source_id=source.id, quote="Dentrix charges $400"),
            )
        ]
    )
    return CompetitorResult(
        map=CompetitorMap(
            findings=[],
            sources=[source],
            confidence=0.6,
            competitors=competitors,
            moat_assessment="nothing obvious",
        )
    )


def test_compete_prints_the_map(wire, monkeypatch):
    store = wire()
    an_idea(store, store.ensure_founder("me"))
    stub(monkeypatch, "CompetitorAgent", a_competitor_result())

    result = runner.invoke(cli.app, ["compete", "ClinicBook"])

    assert result.exit_code == 0
    assert "Dentrix" in result.stdout


def test_an_under_searched_map_says_so_before_anything_else(wire, monkeypatch):
    # Reporting an open field is the most expensive wrong conclusion here.
    store = wire()
    an_idea(store, store.ensure_founder("me"))
    stub(monkeypatch, "CompetitorAgent", a_competitor_result(under_searched=True))

    result = runner.invoke(cli.app, ["compete", "ClinicBook"])

    assert "UNDER-SEARCHED" in result.stdout
    assert "--broaden" in result.stdout


# -- validate ---------------------------------------------------------------


def a_validation_result() -> ValidationResult:
    return ValidationResult(
        plan=ValidationPlan(
            findings=[],
            sources=[],
            confidence=0.6,
            riskiest_assumption="clinics will switch without a mandate",
            tests=[
                ValidationTest(
                    assumption="clinics will pay up front",
                    method="call 10 practice managers",
                    threshold="at least 3 of 10 pay a deposit",
                )
            ],
            interview_script=["What did you do last time booking failed?"],
            kill_criteria="fewer than 3 of 10 agree to a paid pilot",
        ),
        score=EvidenceScore.over([]),
    )


def test_validate_prints_the_kill_criteria(wire, monkeypatch):
    store = wire()
    an_idea(store, store.ensure_founder("me"))
    stub(monkeypatch, "Validation", a_validation_result())

    result = runner.invoke(cli.app, ["validate", "ClinicBook"])

    assert result.exit_code == 0
    assert "fewer than 3 of 10 agree to a paid pilot" in result.stdout


def test_validate_records_the_kill_criteria_before_any_test_runs(wire, monkeypatch):
    # Spec section 4.4: the bar is stored at plan time so it is set by a
    # founder not yet invested in the result.
    store = wire()
    founder = store.ensure_founder("me")
    an_idea(store, founder)
    stub(monkeypatch, "Validation", a_validation_result())

    runner.invoke(cli.app, ["validate", "ClinicBook"])

    decisions = store.decisions(founder)
    assert any("fewer than 3 of 10" in decision.decision for decision in decisions)


# -- critique ---------------------------------------------------------------


def a_critique_result(verdict: Verdict = Verdict.KILL) -> CritiqueResult:
    return CritiqueResult(
        critique=Critique(
            findings=[],
            sources=[],
            confidence=0.7,
            fatal_flaws=["clinics do not switch without a mandate"],
            graveyard_analysis="Betterdoc died here",
            verdict=verdict,
            what_would_change_my_mind="three clinics paying a deposit",
        ),
        score=EvidenceScore.over([]),
    )


def test_critique_prints_the_verdict_and_what_would_change_it(wire, monkeypatch):
    store = wire()
    an_idea(store, store.ensure_founder("me"))
    stub(monkeypatch, "Critic", a_critique_result())

    result = runner.invoke(cli.app, ["critique", "ClinicBook"])

    assert result.exit_code == 0
    assert "VERDICT: KILL" in result.stdout
    assert "three clinics paying a deposit" in result.stdout


def test_a_kill_offers_the_command_but_does_not_run_it(wire, monkeypatch):
    # Retiring the idea is the founder's call, and the kill reason outlives
    # the run, so they write it.
    store = wire()
    founder = store.ensure_founder("me")
    idea = an_idea(store, founder)
    stub(monkeypatch, "Critic", a_critique_result(Verdict.KILL))

    result = runner.invoke(cli.app, ["critique", "ClinicBook"])

    assert "founder idea kill" in result.stdout
    from founder.memory.records import IdeaStatus

    assert store.idea(idea.id).status is not IdeaStatus.KILLED


def test_a_proceed_verdict_offers_no_kill_command(wire, monkeypatch):
    store = wire()
    an_idea(store, store.ensure_founder("me"))
    stub(monkeypatch, "Critic", a_critique_result(Verdict.PROCEED))

    result = runner.invoke(cli.app, ["critique", "ClinicBook"])

    assert "founder idea kill" not in result.stdout


# -- plan -------------------------------------------------------------------


def an_execution_result() -> ExecutionResult:
    return ExecutionResult(
        plan=ExecutionPlan(
            findings=[],
            sources=[],
            confidence=0.6,
            mvp_scope=MvpScope(included=["booking page"], excluded=["payments"]),
            pricing_hypothesis="$99/month per practice",
            first_10_channel="the payments rollout contacts",
            next_actions=[
                NextAction(
                    action="Email the 12 practice managers",
                    owner="founder",
                    due=date(2026, 8, 30),
                    done_when="12 emails sent",
                )
            ],
        )
    )


def test_plan_prints_the_exclusions_and_the_dated_actions(wire, monkeypatch):
    store = wire()
    an_idea(store, store.ensure_founder("me"))
    stub(monkeypatch, "Execution", an_execution_result())

    result = runner.invoke(cli.app, ["plan", "ClinicBook"])

    assert result.exit_code == 0
    assert "deliberately out" in result.stdout
    assert "2026-08-30" in result.stdout


# -- run: the milestone's done-when -----------------------------------------


def test_run_prints_the_dossier_and_then_the_critique(wire, monkeypatch):
    store = wire()
    source = a_source()

    class StubPipeline:
        def __init__(self, **kwargs):
            pass

        def run(self, **kwargs):
            from founder.orchestrator.pipeline import IdeaRunResult
            from founder.memory.slice import MemorySlice

            founder = store.ensure_founder("me")
            return IdeaRunResult(
                idea=an_idea(store, founder),
                research=ResearchResult(
                    dossier=ResearchDossier(
                        findings=[
                            Finding(
                                claim="clinics spend about $1,200 a year",
                                citations=[Citation(source_id=source.id, quote="q")],
                            )
                        ],
                        sources=[source],
                        confidence=0.6,
                        market_size=MarketSize(low=1e8, high=4e8, uncertainty="no data"),
                        incumbents=["Dentrix"],
                        why_now="cloud migration",
                        risks=["lock-in"],
                    )
                ),
                critique=a_critique_result(Verdict.KILL),
                memory_before=MemorySlice(),
                memory_at_critique=MemorySlice(),
                evidence_written=1,
            )

    monkeypatch.setattr(cli, "IdeaRun", StubPipeline)
    monkeypatch.setattr(cli, "MarketResearch", lambda **kwargs: object())
    monkeypatch.setattr(cli, "Critic", lambda **kwargs: object())

    result = runner.invoke(cli.app, ["run", "ClinicBook", "--one-liner", "booking software"])

    assert result.exit_code == 0
    assert "clinics spend about $1,200 a year" in result.stdout
    assert "VERDICT: KILL" in result.stdout
    assert "1 findings filed as evidence" in result.stdout


# -- scout ------------------------------------------------------------------


def a_scout_result(*, surfaced: bool):
    from founder.agents.contracts import SignalDigest, SignalKind, SurfacedSignal
    from founder.agents.scout import Detected, ScoutResult

    source = a_source()
    signals = []
    if surfaced:
        signals = [
            SurfacedSignal(
                kind=SignalKind.REGULATORY,
                summary="the board will require electronic sedation filings",
                why_now="the rule takes effect in January",
                why_you=FoundersEdge(
                    fact_id=uuid.uuid4(),
                    fact_value="shipped payments for 200 dental clinics",
                    why="you already file for these practices",
                ),
                citation=Citation(source_id=source.id, quote="requires electronic filing"),
                fit_score=0.9,
            )
        ]
    return ScoutResult(
        digest=SignalDigest(findings=[], sources=[source], confidence=0.6, signals=signals),
        detected=[
            Detected(
                kind=SignalKind.COST_CURVE,
                summary="a bakery raised sausage roll prices",
                content_hash="abc",
                fit_score=0.1,
                suppressed_because="fit 0.10 is below the 0.60 bar",
            )
        ],
        scanned=11,
    )


def test_scout_prints_a_surfaced_window_with_the_fact_it_intersects(wire, monkeypatch):
    wire()
    stub(monkeypatch, "SignalScout", a_scout_result(surfaced=True))

    result = runner.invoke(cli.app, ["scout"])

    assert result.exit_code == 0, result.output
    assert "shipped payments for 200 dental clinics" in result.output


def test_scout_on_a_quiet_week_still_says_what_it_read(wire, monkeypatch):
    # The cron runs whether or not anything happened. A run that printed
    # nothing would be indistinguishable from a run that failed.
    wire()
    stub(monkeypatch, "SignalScout", a_scout_result(surfaced=False))

    result = runner.invoke(cli.app, ["scout"])

    assert result.exit_code == 0, result.output
    assert "11 pages" in result.output
    assert "sausage roll" in result.output


def test_scout_writes_every_detected_signal_down_surfaced_or_not(wire, monkeypatch):
    from founder.memory.records import SignalStatus

    store = wire()
    founder_id = store.ensure_founder("me")
    stub(monkeypatch, "SignalScout", a_scout_result(surfaced=False))

    runner.invoke(cli.app, ["scout"])

    assert [signal.status for signal in store.signals(founder_id)] == [SignalStatus.SUPPRESSED]


# -- tracing at the edge ------------------------------------------------------


def a_traced(monkeypatch, wire, tracer):
    """Wire the CLI up with a tracer a test can read back.

    The tracer arrives as the fixture conftest already defines for it. Reaching
    into ``tests.conftest`` to build one instead does not work: ``tests`` has
    no ``__init__.py``, so pytest imports the file as top-level ``conftest``
    and there is no ``tests`` package for the import to find.
    """
    store = wire()
    an_idea(store, store.ensure_founder("me"))
    monkeypatch.setattr(cli, "build_tracer", lambda settings: tracer)
    return store, tracer


def test_a_command_flushes_the_tracer_before_it_exits(wire, monkeypatch, tracer):
    # The process is short-lived and the SDK buffers in the background, so an
    # unflushed exit loses the trace the run just wrote.
    a_traced(monkeypatch, wire, tracer)
    stub(monkeypatch, "Validation", a_validation_result())

    result = runner.invoke(cli.app, ["validate", "ClinicBook"])

    assert result.exit_code == 0
    assert tracer.flushed == 1


def test_a_command_that_fails_still_flushes_the_tracer(wire, monkeypatch, tracer):
    # A failed run is the one whose trace is most worth having.
    from founder.models import ModelError

    a_traced(monkeypatch, wire, tracer)

    class Exploding:
        def __init__(self, **kwargs):
            pass

        def __getattr__(self, _):
            def boom(**kwargs):
                raise ModelError("provider is down")

            return boom

    monkeypatch.setattr(cli, "Validation", Exploding)

    result = runner.invoke(cli.app, ["validate", "ClinicBook"])

    assert result.exit_code != 0
    assert tracer.flushed == 1


def test_a_specialist_command_opens_one_run_span(wire, monkeypatch, tracer):
    a_traced(monkeypatch, wire, tracer)
    stub(monkeypatch, "Validation", a_validation_result())

    runner.invoke(cli.app, ["validate", "ClinicBook"])

    assert tracer.names("run") == ["founder validate"]


# -- pitch ------------------------------------------------------------------


def a_pitch_result(*, unevidenced_only: bool = False):
    from founder.agents.contracts import Assumption, PitchDeck, Slide
    from founder.agents.pitch import PitchResult

    source = a_source()
    evidenced = Slide(
        name="Market",
        headline="the market grew",
        findings=[
            Finding(
                claim="clinics spend about $1,200 a year",
                citations=[Citation(source_id=source.id, quote="spend roughly $1,200")],
            )
        ],
    )
    guessed = Slide(
        name="Ask",
        headline="raising 40 lakh",
        assumptions=[
            Assumption(
                claim="40 lakh covers 18 months",
                rests_on="two engineers and no office",
                falsified_by="burn above 2.5 lakh in any of the first three months",
            )
        ],
        gaps=["who else is on the founding team"],
    )
    slides = [guessed] if unevidenced_only else [evidenced, guessed]

    return PitchResult(
        deck=PitchDeck(
            findings=[] if unevidenced_only else [evidenced.findings[0]],
            sources=[] if unevidenced_only else [source],
            confidence=0.5,
            idea_title="ClinicBook",
            slides=slides,
        )
    )


class StubPitchRun:
    def __init__(self, **kwargs):
        pass

    def run(self, **kwargs):
        from founder.orchestrator.pitch_run import PitchRunResult

        return PitchRunResult(
            idea=kwargs["idea"], pitch=a_pitch_result(), memory_at_assembly=None
        )


def _wire_pitch(monkeypatch):
    monkeypatch.setattr(cli, "PitchRun", StubPitchRun)
    for name in ("MarketResearch", "CompetitorAgent", "Execution", "Pitch"):
        monkeypatch.setattr(cli, name, lambda **kwargs: object())


def test_pitch_refuses_an_idea_that_is_not_in_the_ledger(wire, monkeypatch):
    # A deck is for something the founder kept. `founder idea add` is the act
    # of keeping it, and pitching a title nobody chose would be assembling an
    # argument for an idea that does not exist.
    wire()
    _wire_pitch(monkeypatch)

    result = runner.invoke(cli.app, ["pitch", "NeverAdded"])

    assert result.exit_code == 1
    assert "NeverAdded" in result.stdout


def test_pitch_leads_with_the_readiness_count(wire, monkeypatch, tmp_path):
    store = wire()
    an_idea(store, store.ensure_founder("me"))
    _wire_pitch(monkeypatch)

    result = runner.invoke(
        cli.app, ["pitch", "ClinicBook", "--out", str(tmp_path / "deck.md")]
    )

    assert result.exit_code == 0
    assert "1 of 2 slides carry no verified evidence" in result.stdout


def test_pitch_writes_the_deck_where_it_was_told_to(wire, monkeypatch, tmp_path):
    store = wire()
    an_idea(store, store.ensure_founder("me"))
    _wire_pitch(monkeypatch)
    destination = tmp_path / "deck.md"

    result = runner.invoke(cli.app, ["pitch", "ClinicBook", "--out", str(destination)])

    assert result.exit_code == 0
    assert destination.read_text(encoding="utf-8").startswith("# ClinicBook")
    assert str(destination) in result.stdout


def test_the_written_deck_marks_its_assumptions(wire, monkeypatch, tmp_path):
    store = wire()
    an_idea(store, store.ensure_founder("me"))
    _wire_pitch(monkeypatch)
    destination = tmp_path / "deck.md"

    runner.invoke(cli.app, ["pitch", "ClinicBook", "--out", str(destination)])
    written = destination.read_text(encoding="utf-8")

    assert "**Assumption —** 40 lakh covers 18 months" in written
    assert "burn above 2.5 lakh" in written


def test_the_slug_survives_a_title_made_of_punctuation():
    assert cli._slug("!!!") == "idea"
    assert cli._slug("Hourly Coach Switch") == "hourly-coach-switch"

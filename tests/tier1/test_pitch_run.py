"""The ordering, which is the whole point.

Same argument as test_pipeline: a deck composed before the evidence was filed
would be composed from an evidence log that predates everything the run just
did. The assertion that catches it is the count of evidence rows in the slice
Pitch was handed, compared against the one research was handed.
"""

import uuid
from datetime import datetime, timezone

import pytest

from founder.agents.competitor import CompetitorResult
from founder.agents.contracts import (
    Citation,
    CompetitorMap,
    Direction,
    ExecutionPlan,
    Finding,
    MarketSize,
    MvpScope,
    NextAction,
    PitchDeck,
    ResearchDossier,
    Slide,
    Source,
    Strength,
)
from founder.agents.execution import ExecutionResult
from founder.agents.pitch import PitchResult
from founder.agents.research import ResearchResult
from founder.memory.records import IdeaStatus
from founder.memory.slice import MemorySlice
from founder.memory.store import InMemoryStore
from founder.orchestrator.pitch_run import PitchRun

pytestmark = pytest.mark.tier1

NOW = datetime(2026, 8, 17, tzinfo=timezone.utc)


def a_source() -> Source:
    return Source(id=uuid.uuid4(), url="https://example.com/a", fetched_at=NOW)


def _finding(claim: str, source: Source) -> Finding:
    return Finding(
        claim=claim,
        citations=[Citation(source_id=source.id, quote="q")],
        direction=Direction.SUPPORTS,
        strength=Strength.SIGNAL,
    )


class FakeResearcher:
    def __init__(self):
        self.source = a_source()
        self.slices: list[MemorySlice] = []

    def research(self, *, topic, founder_id, max_results, memory):
        self.slices.append(memory)
        return ResearchResult(
            dossier=ResearchDossier(
                findings=[_finding("clinics spend $1,200", self.source)],
                sources=[self.source],
                confidence=0.6,
                market_size=MarketSize(low=1e8, high=4e8, uncertainty="no public data"),
                incumbents=["Dentrix"],
                why_now="cloud migration",
                risks=["lock-in"],
            )
        )


class FakeCompetitor:
    def __init__(self):
        self.source = a_source()

    def map_competition(self, *, idea, founder_id, memory, max_results):
        return CompetitorResult(
            map=CompetitorMap(
                findings=[_finding("Dentrix charges $400", self.source)],
                sources=[self.source],
                confidence=0.5,
                moat_assessment="nothing obvious",
            )
        )


class FakeExecutor:
    def plan(self, *, idea, founder_id, memory):
        return ExecutionResult(
            plan=ExecutionPlan(
                findings=[],
                sources=[],
                confidence=0.5,
                mvp_scope=MvpScope(included=["booking"], excluded=["payments"]),
                pricing_hypothesis="Rs 200 a session",
                first_10_channel="parents at the two turfs we already use",
                next_actions=[
                    NextAction(
                        action="call ten parents",
                        owner="me",
                        due=NOW.date(),
                        done_when="ten calls logged",
                    )
                ],
            )
        )


class FakePitch:
    """Records the slice it composed from, which is what the ordering test reads."""

    def __init__(self, slides: list[Slide] | None = None):
        self.slices: list[MemorySlice] = []
        self._slides = slides or [
            Slide(name="Market", headline="grew"),
            Slide(name="Ask", headline="raising"),
        ]

    def assemble(self, *, idea, memory, research, competition, execution=None):
        self.slices.append(memory)
        return PitchResult(
            deck=PitchDeck(
                findings=[],
                sources=[],
                confidence=0.5,
                idea_title=idea.title,
                slides=self._slides,
            )
        )


def _run(store, pitch=None):
    founder_id = store.ensure_founder("me")
    idea = store.save_idea(
        founder_id=founder_id, title="Hourly Coach Switch", one_liner="book by the hour"
    )
    runner = PitchRun(
        researcher=FakeResearcher(),
        competitor=FakeCompetitor(),
        executor=FakeExecutor(),
        pitch=pitch or FakePitch(),
        store=store,
    )
    return idea, runner.run(founder_id=founder_id, idea=idea, now=NOW)


def test_the_slice_is_reassembled_before_the_deck_is_composed():
    # The line that makes the deck about the research. Without it Pitch reads
    # an evidence log written before either specialist ran.
    store = InMemoryStore()
    pitch = FakePitch()

    _, result = _run(store, pitch)

    assert len(result.memory_at_assembly.evidence) == 2
    assert len(pitch.slices[0].evidence) == 2


def test_verified_findings_from_both_specialists_are_filed_as_evidence():
    store = InMemoryStore()

    _, result = _run(store)

    assert result.evidence_written == 2


def test_evidence_records_which_agent_gathered_it():
    store = InMemoryStore()
    idea, _ = _run(store)

    gathered = {item.gathered_by for item in store.evidence(idea.id)}

    assert gathered == {"market_research", "competitor"}


def test_the_decision_records_the_readiness_count():
    store = InMemoryStore()
    idea, _ = _run(store)

    decisions = store.decisions(idea.founder_id)

    assert "2 of 2 slides carried no verified evidence" in decisions[0].rationale


def test_the_decision_carries_a_date_to_revisit_it():
    store = InMemoryStore()
    idea, _ = _run(store)

    assert store.decisions(idea.founder_id)[0].revisit_after > NOW


def test_nothing_kills_or_changes_the_idea():
    # The orchestrator records; the founder acts. An agent that retired someone's
    # idea on its own authority would be wrong about that once, and once is enough.
    store = InMemoryStore()
    idea, _ = _run(store)

    assert store.ideas(idea.founder_id)[0].status is IdeaStatus.EXPLORING


def test_the_readiness_is_reachable_from_the_result():
    store = InMemoryStore()

    _, result = _run(store)

    assert result.readiness == (2, 2)

"""The orchestrator's read-then-write cycle, with a fake specialist.

M1 is done when two sessions run and the second demonstrably uses what the
first learned. The last test in this file is that sentence, executable.
"""

import uuid
from datetime import datetime, timezone

from founder.agents.contracts import (
    Citation,
    Direction,
    Finding,
    MarketSize,
    ResearchDossier,
    Source,
    Strength,
)
from founder.agents.onboarding import Onboarding
from founder.agents.research import ResearchResult
from founder.memory.inmemory import InMemoryStore
from founder.memory.records import FactKind, Role
from founder.orchestrator.session import ResearchSession

NOW = datetime(2026, 8, 16, tzinfo=timezone.utc)


class FakeResearcher:
    """Returns a fixed dossier, and keeps the slice it was handed."""

    def __init__(self, store, founder_id, *, findings=None):
        self._store = store
        self._founder_id = founder_id
        self._findings = findings
        self.memory = None

    def research(self, *, topic, founder_id, max_results, memory):
        self.memory = memory
        source = self._store.save_source(
            founder_id=founder_id,
            url="https://example.com/dental",
            title="Dental spend",
            body="Dental clinics spend roughly $1,200 per year on practice software.",
        )
        findings = self._findings
        if findings is None:
            findings = [
                Finding(
                    claim="clinics spend about $1,200 a year on software",
                    citations=[Citation(source_id=source.id, quote="spend roughly $1,200")],
                    direction=Direction.SUPPORTS,
                    strength=Strength.SIGNAL,
                )
            ]
        dossier = ResearchDossier(
            findings=findings,
            sources=[source],
            confidence=0.7,
            market_size=MarketSize(low=1e8, high=4e8, uncertainty="no public spend data"),
            incumbents=["Dentrix"],
            why_now="cloud migration",
            risks=["incumbent bundling"],
        )
        return ResearchResult(dossier=dossier, discarded=[])


def a_session(store=None, **kwargs):
    store = store or InMemoryStore()
    founder = store.ensure_founder("test")
    agent = FakeResearcher(store, founder, **kwargs)
    return store, founder, agent, ResearchSession(agent=agent, store=store)


def test_findings_become_evidence_for_the_idea_they_were_gathered_on():
    store, founder, _, session = a_session()

    result = session.run(
        founder_id=founder, topic="dental billing", idea_title="Dental billing autopilot"
    )

    evidence = store.evidence(result.idea.id)
    assert [item.claim for item in evidence] == [
        "clinics spend about $1,200 a year on software"
    ]
    assert evidence[0].direction is Direction.SUPPORTS
    assert evidence[0].gathered_by == "market_research"


def test_evidence_keeps_the_source_that_backs_it():
    store, founder, _, session = a_session()

    result = session.run(founder_id=founder, topic="dental billing", idea_title="Dental billing")

    item = store.evidence(result.idea.id)[0]
    assert item.source_id in store.bodies([item.source_id])


def test_a_run_without_an_idea_still_reads_and_records_but_files_nothing():
    store, founder, _, session = a_session()

    result = session.run(founder_id=founder, topic="dental billing")

    assert result.evidence_written == 0
    assert store.turns(founder)


def test_researching_the_same_idea_twice_extends_one_evidence_log():
    # Two ideas with the same name would split the evidence across rows
    # nobody compares, which is how a scorecard quietly becomes wrong.
    store, founder, _, session = a_session()

    first = session.run(founder_id=founder, topic="dental billing", idea_title="Dental billing")
    second = session.run(founder_id=founder, topic="dental billing", idea_title="Dental billing")

    assert first.idea.id == second.idea.id
    assert len(store.evidence(first.idea.id)) == 2


def test_the_request_is_not_recalled_as_something_already_known():
    # Assembling the slice after recording the question would let the run
    # report the founder's own words back as memory.
    _, founder, agent, session = a_session()

    session.run(founder_id=founder, topic="dental billing")

    assert agent.memory.recent == []


def test_the_conversation_records_both_who_asked_and_what_was_found():
    store, founder, _, session = a_session()

    session.run(founder_id=founder, topic="dental billing", idea_title="Dental billing")

    turns = store.turns(founder)
    assert any(turn.role is Role.FOUNDER and turn.body == "dental billing" for turn in turns)
    assert any(turn.role is Role.AGENT and "Researched dental billing" in turn.body for turn in turns)


def test_the_second_session_researches_with_what_the_first_learned():
    """M1's done-when, executable.

    Session one is an interview. Session two is research on a different day,
    with no shared state but the store — and what the founder said in session
    one has to reach the model in session two, or the memory is decoration.
    """
    store = InMemoryStore()
    founder = store.ensure_founder("session-test")

    # Session one: the founder is interviewed, and says something specific.
    class FixedExtraction:
        def structured(self, **kwargs):
            from founder.agents.onboarding import Extraction, ExtractedFact

            return Extraction(
                facts=[
                    ExtractedFact(
                        kind=FactKind.NETWORK,
                        value="can get 30 dental practice owners on a call this week",
                        evidence_span="30 dental practice owners",
                        inferred=False,
                        confidence=0.95,
                        expires_in_days=None,
                    )
                ]
            )

    # Two questions, because the first opener collects links and is answered
    # by a regex; the network fact this test is about comes from the second.
    Onboarding(model=FixedExtraction(), store=store, max_questions=2).run(
        founder_id=founder,
        ask=lambda question: "I can get 30 dental practice owners on a call this week.",
        now=NOW,
    )

    # Session two: a fresh session object, sharing nothing but the store.
    agent = FakeResearcher(store, founder)
    ResearchSession(agent=agent, store=store).run(
        founder_id=founder, topic="dental billing software", idea_title="Dental billing"
    )

    prompt_context = agent.memory.render()
    assert "30 dental practice owners" in prompt_context
    assert "stated_by_founder" in prompt_context
    # And the interview itself is recalled, not just the extracted fact.
    assert any("dental" in turn.body for turn in agent.memory.recent)


# -- what a session says about itself -----------------------------------------


def test_a_research_session_is_traced_as_one_run_with_its_stages(tracer):
    store = InMemoryStore()
    founder = store.ensure_founder("test")
    agent = FakeResearcher(store, founder)

    ResearchSession(agent=agent, store=store, tracer=tracer).run(
        founder_id=founder, topic="dental billing", idea_title="Dental billing autopilot"
    )

    assert tracer.names() == ["research session", "assemble slice", "research", "file evidence"]


def test_a_session_without_an_idea_is_traced_without_one(tracer):
    # A topic-only run has nothing to file findings against. Inventing a
    # session id for it would group unrelated runs together.
    store = InMemoryStore()
    founder = store.ensure_founder("test")
    agent = FakeResearcher(store, founder)

    ResearchSession(agent=agent, store=store, tracer=tracer).run(
        founder_id=founder, topic="dental billing"
    )

    assert tracer.observations[0].metadata["session_id"] is None

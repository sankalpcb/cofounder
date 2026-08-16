import uuid
from datetime import datetime, timezone

import pytest

from founder.agents.contracts import (
    Citation,
    Critique,
    Direction,
    Finding,
    MarketSize,
    ResearchDossier,
    Source,
    Strength,
    Verdict,
)
from founder.agents.critic import CritiqueResult
from founder.agents.evidence import EvidenceScore
from founder.agents.research import ResearchResult
from founder.memory.records import IdeaStatus
from founder.memory.slice import MemorySlice
from founder.memory.store import InMemoryStore
from founder.orchestrator.pipeline import IdeaRun

pytestmark = pytest.mark.tier1


def a_source() -> Source:
    return Source(
        id=uuid.uuid4(), url="https://example.com/a", fetched_at=datetime.now(timezone.utc)
    )


class FakeResearcher:
    """Returns a fixed dossier, recording the slice it was handed."""

    def __init__(self, findings: list[Finding] | None = None):
        self.source = a_source()
        self._findings = (
            findings
            if findings is not None
            else [
                Finding(
                    claim="clinics spend about $1,200 a year",
                    citations=[Citation(source_id=self.source.id, quote="q")],
                    direction=Direction.SUPPORTS,
                    strength=Strength.SIGNAL,
                )
            ]
        )
        self.slices: list[MemorySlice] = []

    def research(self, *, topic, founder_id, max_results, memory):
        self.slices.append(memory)
        return ResearchResult(
            dossier=ResearchDossier(
                findings=self._findings,
                sources=[self.source],
                confidence=0.6,
                market_size=MarketSize(low=1e8, high=4e8, uncertainty="no public data"),
                incumbents=["Dentrix"],
                why_now="cloud migration",
                risks=["incumbent lock-in"],
            )
        )


class FakeCritic:
    """Returns a fixed verdict, recording the slice it was handed."""

    def __init__(self, verdict: Verdict = Verdict.KILL):
        self._verdict = verdict
        self.slices: list[MemorySlice] = []

    def critique(self, *, idea, founder_id, memory, max_results):
        self.slices.append(memory)
        return CritiqueResult(
            critique=Critique(
                findings=[],
                sources=[],
                confidence=0.7,
                fatal_flaws=["clinics do not switch without a mandate"],
                graveyard_analysis="Betterdoc died here",
                verdict=self._verdict,
                what_would_change_my_mind="three clinics paying a deposit",
            ),
            score=EvidenceScore.over(memory.evidence),
        )


def a_run(store: InMemoryStore, researcher=None, critic=None) -> IdeaRun:
    return IdeaRun(
        researcher=researcher or FakeResearcher(),
        critic=critic or FakeCritic(),
        store=store,
    )


def run_once(store: InMemoryStore, researcher=None, critic=None):
    founder = store.ensure_founder("f")
    return a_run(store, researcher, critic).run(
        founder_id=founder,
        title="ClinicBook",
        one_liner="booking software for dental clinics",
    )


# -- the done-when: idea → research → critique, end to end ------------------


def test_the_run_records_the_idea():
    store = InMemoryStore()

    result = run_once(store)

    assert result.idea.title == "ClinicBook"
    assert store.ideas(result.idea.founder_id)[0].title == "ClinicBook"


def test_research_findings_are_filed_as_evidence():
    store = InMemoryStore()

    result = run_once(store)

    assert result.evidence_written == 1
    assert store.evidence(result.idea.id)[0].claim == "clinics spend about $1,200 a year"


def test_the_critic_sees_the_evidence_the_research_just_wrote():
    # The crux of the whole pipeline. A Critic assembled before the evidence
    # was filed would review an empty log every time and have nothing to be
    # right or wrong about.
    store = InMemoryStore()
    critic = FakeCritic()

    run_once(store, critic=critic)

    claims = [item.claim for item in critic.slices[0].evidence]
    assert "clinics spend about $1,200 a year" in claims


def test_the_researcher_ran_before_any_of_that_evidence_existed():
    store = InMemoryStore()
    researcher = FakeResearcher()

    run_once(store, researcher=researcher)

    assert researcher.slices[0].evidence == []


def test_both_slices_are_returned_so_the_difference_is_visible():
    store = InMemoryStore()

    result = run_once(store)

    assert result.memory_before.evidence == []
    assert result.memory_at_critique.evidence != []


def test_the_verdict_is_reported():
    store = InMemoryStore()

    result = run_once(store, critic=FakeCritic(Verdict.KILL))

    assert result.verdict is Verdict.KILL


# -- the verdict is recorded, never applied ---------------------------------


def test_a_kill_verdict_does_not_kill_the_idea():
    # Acting on a kill is the founder's call. An agent that retired someone's
    # idea on its own authority would be wrong about that once, and once is
    # enough.
    store = InMemoryStore()

    result = run_once(store, critic=FakeCritic(Verdict.KILL))

    assert store.idea(result.idea.id).status is IdeaStatus.EXPLORING
    assert store.idea(result.idea.id).kill_reason is None


def test_the_verdict_is_written_to_the_decisions_log():
    store = InMemoryStore()

    result = run_once(store, critic=FakeCritic(Verdict.PIVOT))

    decision = store.decisions(result.idea.founder_id)[0]
    assert "pivot" in decision.decision
    assert "mandate" in decision.rationale


def test_the_decision_carries_a_date_to_revisit_it():
    # A critique rests on the evidence available on the day, and evidence is
    # exactly what changes.
    store = InMemoryStore()

    result = run_once(store)

    assert store.decisions(result.idea.founder_id)[0].revisit_after is not None


def test_the_run_is_recorded_in_the_conversation_for_a_later_session():
    store = InMemoryStore()

    result = run_once(store, critic=FakeCritic(Verdict.KILL))

    bodies = [turn.body for turn in store.turns(result.idea.founder_id)]
    assert any("Critiqued ClinicBook: kill" in body for body in bodies)


def test_a_run_with_no_surviving_findings_still_reaches_the_critic():
    # An idea nobody could find sources for is exactly the kind that needs
    # arguing with, not the kind that escapes review.
    store = InMemoryStore()
    critic = FakeCritic()

    result = run_once(store, researcher=FakeResearcher(findings=[]), critic=critic)

    assert result.evidence_written == 0
    assert critic.slices != []


def test_running_the_same_idea_twice_reuses_the_idea_row():
    # Titles are unique per founder, so a second pass adds evidence to the
    # existing idea rather than forking a duplicate.
    store = InMemoryStore()

    first = run_once(store)
    second = run_once(store)

    assert first.idea.id == second.idea.id
    assert len(store.ideas(first.idea.founder_id)) == 1


# -- what the run says about itself -------------------------------------------


def test_the_run_is_traced_as_one_span_per_stage(tracer):
    # The ordering is the whole point of this pipeline, and a trace that did
    # not show it would not be worth writing. Research must appear before the
    # critique, with the second slice assembled between them.
    store = InMemoryStore()
    founder = store.ensure_founder("f")

    IdeaRun(researcher=FakeResearcher(), critic=FakeCritic(), store=store, tracer=tracer).run(
        founder_id=founder, title="ClinicBook", one_liner="booking for dental clinics"
    )

    assert tracer.names() == [
        "idea run",
        "assemble slice",
        "research",
        "file evidence",
        "assemble slice",
        "critique",
        "record verdict",
    ]


def test_every_stage_is_nested_under_the_run(tracer):
    store = InMemoryStore()
    founder = store.ensure_founder("f")

    IdeaRun(researcher=FakeResearcher(), critic=FakeCritic(), store=store, tracer=tracer).run(
        founder_id=founder, title="ClinicBook", one_liner="booking for dental clinics"
    )

    assert tracer.observations[0].depth == 0
    assert all(o.depth == 1 for o in tracer.observations[1:])


def test_the_run_is_filed_under_the_idea_it_is_about(tracer):
    # Re-running an idea weeks later should land beside the original rather
    # than in an unrelated trace. That is the comparison the 30-day revisit
    # cycle exists to invite.
    store = InMemoryStore()
    founder = store.ensure_founder("f")

    result = IdeaRun(
        researcher=FakeResearcher(), critic=FakeCritic(), store=store, tracer=tracer
    ).run(founder_id=founder, title="ClinicBook", one_liner="booking for dental clinics")

    assert tracer.observations[0].metadata["session_id"] == str(result.idea.id)


def test_the_verdict_is_recorded_on_the_run(tracer):
    store = InMemoryStore()
    founder = store.ensure_founder("f")

    IdeaRun(
        researcher=FakeResearcher(), critic=FakeCritic(Verdict.PIVOT), store=store, tracer=tracer
    ).run(founder_id=founder, title="ClinicBook", one_liner="booking for dental clinics")

    assert tracer.observations[0].output["verdict"] == "pivot"


def test_the_evidence_count_is_recorded_on_its_own_step(tracer):
    # A run that filed nothing looks identical to one that filed six, unless
    # the number is written down where the run can be read back.
    store = InMemoryStore()
    founder = store.ensure_founder("f")

    IdeaRun(researcher=FakeResearcher(), critic=FakeCritic(), store=store, tracer=tracer).run(
        founder_id=founder, title="ClinicBook", one_liner="booking for dental clinics"
    )

    filed = [o for o in tracer.observations if o.name == "file evidence"][0]
    assert filed.output == {"evidence_written": 1}


def test_an_untraced_run_still_produces_its_result():
    store = InMemoryStore()

    result = run_once(store)

    assert result.verdict is not None

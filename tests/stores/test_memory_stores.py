"""The contract for the six stores M1 adds. Both implementations, one suite.

What is asserted here is not "the rows come back" — it is the anti-rot rules
from spec section 3, because those are what stop memory turning into a pile of
untraceable half-truths: contradictions do not overwrite, inferences are
capped, volatile facts expire, and a killed idea must say why.
"""

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from founder.memory.records import (
    Direction,
    FactKind,
    IdeaStatus,
    Role,
    RuleViolation,
    SignalKind,
    SignalStatus,
    Strength,
    inferred_by,
)
from founder.memory.store import MemoryStore

NOW = datetime(2026, 8, 16, tzinfo=timezone.utc)


def a_fact(store: MemoryStore, founder: uuid.UUID, **overrides):
    kwargs = dict(
        founder_id=founder,
        kind=FactKind.SKILL,
        value="ships production Python daily",
        confidence=0.9,
        source="stated_by_founder",
    )
    kwargs.update(overrides)
    return store.save_profile_fact(**kwargs)


def an_idea(store: MemoryStore, founder: uuid.UUID, title="Dental billing autopilot"):
    return store.save_idea(
        founder_id=founder, title=title, one_liner="Chase unpaid dental claims automatically"
    )


# -- profile facts ---------------------------------------------------------


def test_a_fact_comes_back_with_its_provenance(store: MemoryStore, founder: uuid.UUID):
    fact = a_fact(store, founder)

    assert fact.value == "ships production Python daily"
    assert fact.source == "stated_by_founder"
    assert store.profile_facts(founder) == [fact]


def test_a_contradicting_fact_does_not_overwrite_the_old_one(store: MemoryStore, founder: uuid.UUID):
    # Anti-rot rule 3. Both rows survive; retrieval prefers the newest and the
    # conflict is surfaced to the founder rather than resolved silently.
    old = a_fact(store, founder, kind=FactKind.CAPITAL, value="18 months of runway")
    new = a_fact(store, founder, kind=FactKind.CAPITAL, value="4 months of runway")

    assert store.profile_facts(founder) == [new, old]


def test_an_inference_cannot_claim_more_confidence_than_an_inference_may(
    store: MemoryStore, founder: uuid.UUID
):
    with pytest.raises(RuleViolation):
        a_fact(store, founder, source=inferred_by("onboarding"), confidence=0.95)


def test_an_inference_within_the_cap_is_stored(store: MemoryStore, founder: uuid.UUID):
    fact = a_fact(store, founder, source=inferred_by("onboarding"), confidence=0.7)

    assert fact in store.profile_facts(founder)


def test_an_expired_fact_is_not_returned_by_default(store: MemoryStore, founder: uuid.UUID):
    # "Has six months of runway" is true in March and dangerous in September.
    a_fact(
        store,
        founder,
        kind=FactKind.CAPITAL,
        value="6 months of runway",
        observed_at=NOW - timedelta(days=200),
        stale_after=NOW - timedelta(days=20),
    )

    assert store.profile_facts(founder, now=NOW) == []


def test_an_expired_fact_can_still_be_asked_for(store: MemoryStore, founder: uuid.UUID):
    # Expired is not deleted: re-verifying a lapsed fact needs its old value.
    fact = a_fact(
        store,
        founder,
        kind=FactKind.CAPITAL,
        value="6 months of runway",
        stale_after=NOW - timedelta(days=20),
    )

    assert store.profile_facts(founder, include_stale=True, now=NOW) == [fact]


def test_facts_can_be_narrowed_to_the_kinds_a_task_needs(store: MemoryStore, founder: uuid.UUID):
    skill = a_fact(store, founder, kind=FactKind.SKILL)
    a_fact(store, founder, kind=FactKind.NETWORK, value="knows 30 dentists")

    assert store.profile_facts(founder, kinds=[FactKind.SKILL]) == [skill]


def test_one_founders_facts_are_invisible_to_another(store: MemoryStore):
    one = store.ensure_founder(f"test-{uuid.uuid4()}")
    two = store.ensure_founder(f"test-{uuid.uuid4()}")
    a_fact(store, one)

    assert store.profile_facts(two) == []


# -- ideas -----------------------------------------------------------------


def test_an_idea_starts_out_exploring(store: MemoryStore, founder: uuid.UUID):
    idea = an_idea(store, founder)

    assert idea.status is IdeaStatus.EXPLORING
    assert idea.kill_reason is None


def test_recording_the_same_idea_twice_returns_the_same_idea(store: MemoryStore, founder: uuid.UUID):
    # A second research run on the same topic must extend that idea's evidence
    # rather than fork a twin whose evidence nobody compares.
    first = an_idea(store, founder)
    second = an_idea(store, founder)

    assert first.id == second.id


def test_killing_an_idea_records_why(store: MemoryStore, founder: uuid.UUID):
    idea = an_idea(store, founder)

    killed = store.set_idea_status(
        idea_id=idea.id, status=IdeaStatus.KILLED, kill_reason="incumbent bundles it free"
    )

    assert killed.status is IdeaStatus.KILLED
    assert killed.kill_reason == "incumbent bundles it free"


def test_an_idea_cannot_be_killed_without_a_reason(store: MemoryStore, founder: uuid.UUID):
    # Without a reason the system re-proposes the same dead idea six weeks on.
    idea = an_idea(store, founder)

    with pytest.raises(RuleViolation):
        store.set_idea_status(idea_id=idea.id, status=IdeaStatus.KILLED)


def test_ideas_can_be_narrowed_to_a_status(store: MemoryStore, founder: uuid.UUID):
    alive = an_idea(store, founder, title="Dental billing autopilot")
    dead = an_idea(store, founder, title="Yet another CRM")
    store.set_idea_status(idea_id=dead.id, status=IdeaStatus.KILLED, kill_reason="crowded")

    assert store.ideas(founder, statuses=[IdeaStatus.EXPLORING]) == [alive]


# -- evidence --------------------------------------------------------------


def test_evidence_records_direction_and_strength(store: MemoryStore, founder: uuid.UUID):
    idea = an_idea(store, founder)

    item = store.save_evidence(
        founder_id=founder,
        idea_id=idea.id,
        claim="Clinics lose 4% of revenue to unpaid claims",
        direction=Direction.SUPPORTS,
        strength=Strength.SIGNAL,
        gathered_by="market_research",
    )

    assert (item.direction, item.strength) == (Direction.SUPPORTS, Strength.SIGNAL)
    assert store.evidence(idea.id) == [item]


def test_evidence_can_cite_a_source(store: MemoryStore, founder: uuid.UUID):
    idea = an_idea(store, founder)
    source = store.save_source(
        founder_id=founder, url="https://example.com/a", title="t", body="Clinics lose 4%."
    )

    item = store.save_evidence(
        founder_id=founder,
        idea_id=idea.id,
        claim="Clinics lose 4% of revenue",
        direction=Direction.SUPPORTS,
        strength=Strength.PROOF,
        gathered_by="market_research",
        source_id=source.id,
    )

    assert item.source_id == source.id


def test_evidence_about_an_idea_that_does_not_exist_is_refused(
    store: MemoryStore, founder: uuid.UUID
):
    with pytest.raises(KeyError):
        store.save_evidence(
            founder_id=founder,
            idea_id=uuid.uuid4(),
            claim="orphaned",
            direction=Direction.NEUTRAL,
            strength=Strength.ANECDOTE,
            gathered_by="market_research",
        )


# -- decisions -------------------------------------------------------------


def test_a_decision_keeps_its_rationale(store: MemoryStore, founder: uuid.UUID):
    decision = store.save_decision(
        founder_id=founder,
        decision="Charge per clinic, not per seat",
        rationale="Seat counts churn monthly; clinic counts do not",
    )

    assert store.decisions(founder) == [decision]


def test_only_expired_decisions_come_back_when_asking_what_is_due(
    store: MemoryStore, founder: uuid.UUID
):
    # An assumption with an expiry is the point: it gets revisited rather than
    # silently outliving the reasoning behind it.
    due = store.save_decision(
        founder_id=founder,
        decision="Assume dentists will not self-serve",
        rationale="No evidence either way yet",
        revisit_after=NOW - timedelta(days=1),
    )
    store.save_decision(
        founder_id=founder,
        decision="Assume clinics pay annually",
        rationale="Two interviews said so",
        revisit_after=NOW + timedelta(days=30),
    )

    assert store.decisions(founder, due_before=NOW) == [due]


# -- conversations ---------------------------------------------------------


def test_turns_come_back_newest_first(store: MemoryStore, founder: uuid.UUID):
    first = store.append_turn(founder_id=founder, role=Role.FOUNDER, body="What should I build?")
    second = store.append_turn(
        founder_id=founder, role=Role.AGENT, body="Start with dental billing", agent="orchestrator"
    )

    assert store.turns(founder) == [second, first]


def test_a_turn_records_which_agent_spoke(store: MemoryStore, founder: uuid.UUID):
    turn = store.append_turn(
        founder_id=founder, role=Role.AGENT, body="Dossier ready", agent="market_research"
    )

    assert turn.agent == "market_research"


def test_questions_asked_returns_what_one_agent_put_to_the_founder(
    store: MemoryStore, founder: uuid.UUID
):
    # What lets an abandoned interview be resumed: the transcript already
    # records every question that got an answer, so nothing else has to.
    store.append_turn(
        founder_id=founder, role=Role.AGENT, body="What have you shipped?", agent="onboarding"
    )
    store.append_turn(founder_id=founder, role=Role.FOUNDER, body="A payments integration")

    assert store.questions_asked(founder, agent="onboarding") == {"What have you shipped?"}


def test_questions_asked_ignores_other_agents_and_the_founders_own_words(
    store: MemoryStore, founder: uuid.UUID
):
    # A founder who happens to type a question back is not asking themselves
    # one, and a dossier headline from another agent is not an interview
    # question. Either one counted would silently skip an opener.
    store.append_turn(
        founder_id=founder, role=Role.AGENT, body="Dossier ready", agent="market_research"
    )
    store.append_turn(founder_id=founder, role=Role.FOUNDER, body="What have you shipped?")

    assert store.questions_asked(founder, agent="onboarding") == set()


def test_questions_asked_is_empty_for_a_founder_who_has_said_nothing(
    store: MemoryStore, founder: uuid.UUID
):
    assert store.questions_asked(founder, agent="onboarding") == set()


def test_search_finds_the_turn_that_shares_the_most_terms(store: MemoryStore, founder: uuid.UUID):
    store.append_turn(founder_id=founder, role=Role.FOUNDER, body="I want to work on dental billing")
    store.append_turn(founder_id=founder, role=Role.FOUNDER, body="Maybe something about logistics")

    found = store.search_turns(founder, "dental billing")

    assert len(found) == 1
    assert "dental billing" in found[0].body


def test_search_returns_nothing_for_a_query_of_only_stopwords(
    store: MemoryStore, founder: uuid.UUID
):
    # Both stores drop stopwords, so "what is the" must not match everything
    # in one implementation and nothing in the other.
    store.append_turn(founder_id=founder, role=Role.FOUNDER, body="What is the plan")

    assert store.search_turns(founder, "what is the") == []


# -- signals ---------------------------------------------------------------


def test_the_same_event_is_never_stored_twice(store: MemoryStore, founder: uuid.UUID):
    first = store.save_signal(
        founder_id=founder,
        kind=SignalKind.REGULATORY,
        summary="CMS changes dental claim coding in 2027",
        content_hash="abc123",
        fit_score=0.8,
    )
    second = store.save_signal(
        founder_id=founder,
        kind=SignalKind.REGULATORY,
        summary="CMS changes dental claim coding in 2027",
        content_hash="abc123",
        fit_score=0.8,
    )

    assert first.id == second.id
    assert len(store.signals(founder)) == 1


def test_a_suppressed_signal_is_stored_but_separable(store: MemoryStore, founder: uuid.UUID):
    # Below-threshold signals are kept, never surfaced. Storing them is what
    # makes the weekly ceiling auditable rather than a claim.
    store.save_signal(
        founder_id=founder,
        kind=SignalKind.PLATFORM,
        summary="Some API deprecation nobody cares about",
        content_hash="def456",
        fit_score=0.1,
        status=SignalStatus.SUPPRESSED,
    )

    assert store.signals(founder, statuses=[SignalStatus.SURFACED]) == []
    assert len(store.signals(founder, statuses=[SignalStatus.SUPPRESSED])) == 1


def test_surfacing_a_signal_records_when(store: MemoryStore, founder: uuid.UUID):
    signal = store.save_signal(
        founder_id=founder,
        kind=SignalKind.COST_CURVE,
        summary="Inference cost per token halves again",
        content_hash="ghi789",
        fit_score=0.9,
    )

    surfaced = store.mark_signal_surfaced(signal.id, at=NOW)

    assert surfaced.status is SignalStatus.SURFACED
    assert surfaced.surfaced_at == NOW


# -- deletion --------------------------------------------------------------


def a_populated_founder(store: MemoryStore, handle: str) -> uuid.UUID:
    """One row in every table that hangs off a founder."""
    founder = store.ensure_founder(handle)
    idea = an_idea(store, founder)
    a_fact(store, founder)
    source = store.save_source(
        founder_id=founder, url=f"https://example.com/{handle}", title="t", body="Clinics lose 4%."
    )
    store.save_evidence(
        founder_id=founder,
        idea_id=idea.id,
        claim="Clinics lose 4% of revenue",
        direction=Direction.SUPPORTS,
        strength=Strength.PROOF,
        gathered_by="market_research",
        source_id=source.id,
    )
    store.save_decision(
        founder_id=founder,
        decision="Charge per clinic, not per seat",
        rationale="Seat counts churn monthly",
    )
    store.append_turn(founder_id=founder, role=Role.FOUNDER, body="I ship Python daily")
    store.save_signal(
        founder_id=founder,
        kind=SignalKind.PLATFORM,
        summary="An API deprecation",
        content_hash=f"hash-{handle}",
        fit_score=0.9,
    )
    return founder


def test_deleting_a_founder_removes_everything_that_hangs_off_them(store: MemoryStore):
    founder = a_populated_founder(store, f"doomed-{uuid.uuid4()}")

    store.delete_founder(founder)

    assert store.profile_facts(founder) == []
    assert store.ideas(founder) == []
    assert store.decisions(founder) == []
    assert store.turns(founder) == []
    assert store.signals(founder) == []


def test_deleting_a_founder_leaves_another_founder_untouched(store: MemoryStore):
    # The half that fails silently: a delete scoped to the wrong column takes
    # a stranger's memory with it and nothing in the output says so.
    doomed = a_populated_founder(store, f"doomed-{uuid.uuid4()}")
    bystander = a_populated_founder(store, f"bystander-{uuid.uuid4()}")

    store.delete_founder(doomed)

    assert len(store.profile_facts(bystander)) == 1
    assert len(store.ideas(bystander)) == 1
    assert len(store.decisions(bystander)) == 1
    assert len(store.turns(bystander)) == 1
    assert len(store.signals(bystander)) == 1


def test_what_a_delete_reports_is_what_it_removed(store: MemoryStore):
    founder = a_populated_founder(store, f"doomed-{uuid.uuid4()}")

    counts = store.delete_founder(founder)

    assert counts.facts == 1
    assert counts.ideas == 1
    assert counts.evidence == 1
    assert counts.decisions == 1
    assert counts.turns == 1
    assert counts.signals == 1
    assert counts.sources == 1
    assert counts.total() == 7


def test_deleting_a_founder_who_has_nothing_reports_nothing(store: MemoryStore):
    founder = store.ensure_founder(f"empty-{uuid.uuid4()}")

    counts = store.delete_founder(founder)

    assert counts.total() == 0


def test_a_deleted_founder_handle_is_free_to_start_over(store: MemoryStore):
    # `reset` exists so the founder can be interviewed again. A handle that
    # came back with its old id would hand them back the memory they wiped.
    handle = f"restart-{uuid.uuid4()}"
    first = a_populated_founder(store, handle)

    store.delete_founder(first)
    second = store.ensure_founder(handle)

    assert second != first
    assert store.profile_facts(second) == []


def test_a_link_is_a_kind_the_store_accepts(store: MemoryStore, founder: uuid.UUID):
    # The kind is constrained by a CHECK in the migration as well as by the
    # enum, so this fails against a database that has not run 003.
    fact = a_fact(store, founder, kind=FactKind.LINK, value="https://github.com/me", confidence=1.0)

    assert store.profile_facts(founder) == [fact]


def test_counting_a_founders_memory_does_not_remove_it(store: MemoryStore):
    # The confirmation prompt has to say what is at stake before anything is
    # destroyed, which a count taken by the delete itself cannot do.
    founder = a_populated_founder(store, f"counted-{uuid.uuid4()}")

    counts = store.memory_counts(founder)

    assert counts.total() == 7
    assert store.memory_counts(founder) == counts
    assert len(store.profile_facts(founder)) == 1


def test_the_count_and_the_delete_agree(store: MemoryStore):
    founder = a_populated_founder(store, f"counted-{uuid.uuid4()}")

    assert store.memory_counts(founder) == store.delete_founder(founder)

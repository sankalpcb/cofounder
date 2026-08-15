"""Slice assembly against the in-memory store — no database, no model.

This is the boundary the design rests on: if a slice can be built and read
without Postgres, every specialist can be tested without one too.
"""

import uuid
from datetime import datetime, timedelta, timezone

from founder.memory.inmemory import InMemoryStore
from founder.memory.records import (
    Direction,
    FactKind,
    IdeaStatus,
    Role,
    Strength,
    inferred_by,
)
from founder.memory.slice import MemorySlice, SliceLimits, assemble

NOW = datetime(2026, 8, 16, tzinfo=timezone.utc)


def a_store():
    store = InMemoryStore()
    founder = store.ensure_founder("test")
    return store, founder


def test_a_founder_with_no_history_gets_an_empty_slice():
    store, founder = a_store()

    assert assemble(store, founder_id=founder, task="dental billing", now=NOW).is_empty


def test_the_profile_is_ranked_against_the_task():
    store, founder = a_store()
    store.save_profile_fact(
        founder_id=founder,
        kind=FactKind.SKILL,
        value="built billing systems for dental clinics",
        confidence=0.9,
        source="stated_by_founder",
    )
    store.save_profile_fact(
        founder_id=founder,
        kind=FactKind.OBSESSION,
        value="plays competitive chess",
        confidence=0.9,
        source="stated_by_founder",
    )

    slice_ = assemble(store, founder_id=founder, task="dental billing", now=NOW)

    assert slice_.profile[0].value == "built billing systems for dental clinics"


def test_an_expired_fact_never_reaches_a_specialist():
    store, founder = a_store()
    store.save_profile_fact(
        founder_id=founder,
        kind=FactKind.CAPITAL,
        value="6 months of runway",
        confidence=1.0,
        source="stated_by_founder",
        observed_at=NOW - timedelta(days=200),
        stale_after=NOW - timedelta(days=20),
    )

    assert assemble(store, founder_id=founder, task="runway", now=NOW).profile == []


def test_a_contradiction_is_carried_for_the_founder_to_resolve():
    store, founder = a_store()
    store.save_profile_fact(
        founder_id=founder,
        kind=FactKind.CAPITAL,
        value="18 months of runway",
        confidence=1.0,
        source="stated_by_founder",
        observed_at=NOW - timedelta(days=200),
    )
    store.save_profile_fact(
        founder_id=founder,
        kind=FactKind.CAPITAL,
        value="4 months of runway",
        confidence=1.0,
        source="stated_by_founder",
        observed_at=NOW - timedelta(days=2),
    )

    slice_ = assemble(store, founder_id=founder, task="runway", now=NOW)

    assert [fact.value for fact in slice_.profile] == ["4 months of runway"]
    assert len(slice_.conflicts) == 1
    # The superseded value is still visible — surfaced, not resolved.
    assert "18 months of runway" in slice_.render()


def test_dead_ideas_travel_with_their_kill_reasons():
    store, founder = a_store()
    dead = store.save_idea(founder_id=founder, title="Yet another CRM", one_liner="A CRM, again")
    store.set_idea_status(
        idea_id=dead.id, status=IdeaStatus.KILLED, kill_reason="four incumbents give it away free"
    )

    slice_ = assemble(store, founder_id=founder, task="crm", now=NOW)

    assert slice_.dead_ideas[0].kill_reason == "four incumbents give it away free"
    assert "do not re-propose" in slice_.render()


def test_evidence_is_scoped_to_the_active_idea():
    store, founder = a_store()
    active = store.save_idea(founder_id=founder, title="Dental billing", one_liner="Chase claims")
    other = store.save_idea(founder_id=founder, title="Vet billing", one_liner="Chase vet claims")
    store.save_evidence(
        founder_id=founder,
        idea_id=active.id,
        claim="Clinics lose 4% of revenue to unpaid claims",
        direction=Direction.SUPPORTS,
        strength=Strength.SIGNAL,
        gathered_by="market_research",
    )
    store.save_evidence(
        founder_id=founder,
        idea_id=other.id,
        claim="Vets already use a bundled tool",
        direction=Direction.REFUTES,
        strength=Strength.SIGNAL,
        gathered_by="market_research",
    )

    slice_ = assemble(
        store, founder_id=founder, task="dental billing", active_idea_id=active.id, now=NOW
    )

    assert [item.claim for item in slice_.evidence] == [
        "Clinics lose 4% of revenue to unpaid claims"
    ]


def test_the_scorecard_counts_rather_than_scores():
    # A tally is a sentence a founder can argue with. A single number is not,
    # and the weighted aggregation is an M2 question nobody has calibrated.
    store, founder = a_store()
    idea = store.save_idea(founder_id=founder, title="Dental billing", one_liner="Chase claims")
    for direction in (Direction.SUPPORTS, Direction.SUPPORTS, Direction.REFUTES):
        store.save_evidence(
            founder_id=founder,
            idea_id=idea.id,
            claim=f"claim {uuid.uuid4()}",
            direction=direction,
            strength=Strength.ANECDOTE,
            gathered_by="market_research",
        )

    slice_ = assemble(
        store, founder_id=founder, task="dental", active_idea_id=idea.id, now=NOW
    )

    assert slice_.scorecard().by_direction(Direction.SUPPORTS) == 2
    assert slice_.scorecard().proof_count() == 0
    assert "0 of proof strength" in slice_.render()


def test_earlier_conversation_about_the_task_is_recalled():
    store, founder = a_store()
    store.append_turn(founder_id=founder, role=Role.FOUNDER, body="I keep coming back to dental billing")
    store.append_turn(founder_id=founder, role=Role.FOUNDER, body="Unrelated chatter about weather")

    slice_ = assemble(store, founder_id=founder, task="dental billing", now=NOW)

    assert "dental billing" in slice_.recent[0].body


def test_a_slice_stays_bounded_no_matter_how_long_the_history_is():
    store, founder = a_store()
    for index in range(50):
        store.append_turn(founder_id=founder, role=Role.FOUNDER, body=f"session note {index}")

    slice_ = assemble(
        store, founder_id=founder, task="session", now=NOW, limits=SliceLimits(recent=3)
    )

    assert len(slice_.recent) == 3


def test_long_fragments_are_trimmed_rather_than_dropped():
    store, founder = a_store()
    store.append_turn(founder_id=founder, role=Role.FOUNDER, body="dental " + "x" * 2000)

    rendered = assemble(store, founder_id=founder, task="dental", now=NOW).render(
        fragment_chars=100
    )

    assert "…" in rendered
    assert len(max(rendered.splitlines(), key=len)) < 200


def test_the_rendered_slice_shows_where_each_fact_came_from():
    # A specialist should weigh "the founder said so" differently from
    # "another agent guessed", so provenance travels into the prompt.
    store, founder = a_store()
    store.save_profile_fact(
        founder_id=founder,
        kind=FactKind.NETWORK,
        value="knows 30 dentists",
        confidence=0.6,
        source=inferred_by("onboarding"),
    )

    rendered = assemble(store, founder_id=founder, task="dentists", now=NOW).render()

    assert "inferred:onboarding" in rendered
    assert "confidence 0.6" in rendered


def test_an_empty_slice_renders_to_nothing_at_all():
    # Not to a heading with nothing under it: an empty section reads as
    # "we looked and there is nothing", which is a claim, not a blank.
    assert MemorySlice().render() == ""

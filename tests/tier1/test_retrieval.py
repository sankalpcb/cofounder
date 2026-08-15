"""Ranking is pure, so it is tested without a database or a model.

The behaviours asserted here are the ones that decide whether a slice feels
like the system remembers this founder: the newest word on a contradiction
wins, a fact about the task beats an unrelated one, and a founder's own
statement outranks an agent's guess.
"""

import uuid
from datetime import datetime, timedelta, timezone

from founder.memory.records import FactKind, ProfileFact, Role, ConversationTurn, inferred_by
from founder.memory.retrieval import (
    DEFAULT_HALF_LIFE_DAYS,
    conflicts,
    rank_facts,
    rank_turns,
    recency,
    relevance,
)

NOW = datetime(2026, 8, 16, tzinfo=timezone.utc)
FOUNDER = uuid.uuid4()


def fact(value, *, kind=FactKind.SKILL, confidence=0.9, source="stated_by_founder", days_ago=0):
    return ProfileFact(
        id=uuid.uuid4(),
        founder_id=FOUNDER,
        kind=kind,
        value=value,
        confidence=confidence,
        source=source,
        observed_at=NOW - timedelta(days=days_ago),
    )


def turn(body, *, days_ago=0, role=Role.FOUNDER):
    return ConversationTurn(
        id=uuid.uuid4(),
        founder_id=FOUNDER,
        role=role,
        agent=None,
        body=body,
        created_at=NOW - timedelta(days=days_ago),
    )


def test_recency_halves_over_a_half_life():
    assert recency(NOW - timedelta(days=DEFAULT_HALF_LIFE_DAYS), NOW) == 0.5


def test_recency_does_not_decay_a_fact_recorded_now():
    assert recency(NOW, NOW) == 1.0


def test_relevance_is_zero_for_text_with_nothing_in_common():
    assert relevance("dental billing software", "I once ran a bakery") == 0.0


def test_relevance_rises_with_shared_terms():
    task = "dental billing software"
    assert relevance(task, "billing software for dental clinics") > relevance(task, "software")


def test_a_fact_about_the_task_outranks_an_unrelated_one():
    on_topic = fact("built billing systems for dental clinics")
    off_topic = fact("plays competitive chess")

    assert rank_facts([off_topic, on_topic], "dental billing", now=NOW)[0] == on_topic


def test_a_founders_statement_outranks_an_agents_inference():
    # Same words, same age: only provenance separates them, and it should.
    stated = fact("knows dentists", confidence=1.0)
    guessed = fact("knows dentists", confidence=0.7, source=inferred_by("onboarding"))

    ranked = rank_facts([guessed, stated], "dentists", now=NOW)

    assert ranked[0] == stated


def test_a_recent_fact_outranks_an_old_one_that_says_as_much():
    old = fact("ships Python", days_ago=400)
    new = fact("ships Python daily", days_ago=1)

    assert rank_facts([old, new], "python", now=NOW)[0] == new


def test_facts_are_returned_even_when_nothing_matches_the_task():
    # An empty profile section is close to a failure: the profile is what
    # makes advice non-generic, so ranking must degrade rather than filter.
    facts = [fact("plays competitive chess"), fact("lives in Bangalore")]

    assert len(rank_facts(facts, "quantum computing", now=NOW)) == 2


def test_a_contradiction_is_reported_newest_first():
    old = fact("18 months of runway", kind=FactKind.CAPITAL, days_ago=200)
    new = fact("4 months of runway", kind=FactKind.CAPITAL, days_ago=2)

    found = conflicts([old, new])

    assert len(found) == 1
    assert (found[0].newest, found[0].older) == (new, old)


def test_the_superseded_side_of_a_contradiction_is_not_ranked():
    # Showing a specialist both invites it to average them, and the average of
    # 18 months and 4 months of runway is the one answer that is certainly wrong.
    old = fact("18 months of runway", kind=FactKind.CAPITAL, days_ago=200)
    new = fact("4 months of runway", kind=FactKind.CAPITAL, days_ago=2)

    assert rank_facts([old, new], "runway", now=NOW) == [new]


def test_unrelated_facts_of_one_kind_are_not_a_contradiction():
    first = fact("raised a $200k angel round", kind=FactKind.CAPITAL)
    second = fact("4 months of runway", kind=FactKind.CAPITAL)

    assert conflicts([first, second]) == []


def test_facts_of_different_kinds_never_contradict():
    skill = fact("runs 10k daily", kind=FactKind.SKILL)
    obsession = fact("runs 10k daily", kind=FactKind.OBSESSION)

    assert conflicts([skill, obsession]) == []


def test_a_turn_about_the_task_outranks_a_newer_irrelevant_one():
    relevant = turn("we decided against per-seat pricing for dental clinics", days_ago=60)
    chatter = turn("thanks, talk tomorrow", days_ago=1)

    assert rank_turns([chatter, relevant], "dental pricing", now=NOW)[0] == relevant


def test_ranking_respects_the_limit_it_is_given():
    facts = [
        fact("writes Rust"),
        fact("knows 30 dentists", kind=FactKind.NETWORK),
        fact("two evenings a week", kind=FactKind.CONSTRAINT),
        fact("obsessed with logistics", kind=FactKind.OBSESSION),
    ]

    assert len(rank_facts(facts, "anything", now=NOW, limit=3)) == 3


def test_a_fact_restated_in_a_later_session_is_listed_once():
    # Two rows, one fact. Listing it twice would read as two independent
    # pieces of evidence for the same thing.
    first = fact("knows 30 dentists", kind=FactKind.NETWORK, days_ago=90)
    again = fact("Knows 30 dentists", kind=FactKind.NETWORK, days_ago=1)

    assert rank_facts([first, again], "dentists", now=NOW) == [again]


def test_a_restatement_is_not_reported_as_a_contradiction():
    first = fact("knows 30 dentists", kind=FactKind.NETWORK, days_ago=90)
    again = fact("knows 30 dentists", kind=FactKind.NETWORK, days_ago=1)

    assert conflicts([first, again]) == []


def test_three_revisions_are_two_contradictions_against_the_current_one():
    oldest = fact("18 months of runway", kind=FactKind.CAPITAL, days_ago=300)
    middle = fact("9 months of runway", kind=FactKind.CAPITAL, days_ago=150)
    newest = fact("4 months of runway", kind=FactKind.CAPITAL, days_ago=2)

    found = conflicts([oldest, middle, newest])

    assert [(c.newest, c.older) for c in found] == [(newest, middle), (newest, oldest)]

"""Ranking what memory returns.

Stores filter and order; they do not rank. Ranking lives here so it is tuned
in one place rather than in seven specialists, and so it is testable without a
database — every function below is pure.

Three legs, because each fails differently:

- **Relevance** — does this text share the task's words? Wrong on synonyms,
  which is exactly what the semantic leg is for once an embedder exists.
- **Recency** — a founder's runway, tools and network change. An old fact is
  not false, but a newer one about the same thing wins.
- **Confidence** — a founder's own statement outranks an agent's inference,
  which is what the confidence cap on inferences is for.

Relevance alone would surface the same fact for every task; recency alone
would surface whatever was typed last. The combination is what makes a slice
feel like the system remembers this founder rather than the last five minutes.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from founder.memory.records import ConversationTurn, ProfileFact
from founder.memory.text import overlap, tokenise
from founder.models.embeddings import Embedder, cosine

#: A fact half-forgets in six months. Long enough that a skill stated in
#: January still ranks in June; short enough that a stale constraint sinks.
DEFAULT_HALF_LIFE_DAYS = 180.0

_RELEVANCE_WEIGHT = 0.55
_RECENCY_WEIGHT = 0.25
_CONFIDENCE_WEIGHT = 0.20

#: How much of relevance the semantic leg takes once an embedder exists. Half:
#: the two legs disagree in useful ways, and letting either dominate would
#: mean either missing synonyms or drifting off topic entirely.
_SEMANTIC_SHARE = 0.5

#: Two facts of the same kind this similar are talking about the same thing.
#: Tuned to separate "18 months of runway" from "4 months of runway" (a
#: contradiction) from "raised a $200k angel round" (a different fact).
CONFLICT_THRESHOLD = 0.4


@dataclass(frozen=True)
class Conflict:
    """Two facts of one kind that contradict each other.

    Anti-rot rule 3: the newer one wins in retrieval, but the older one is not
    deleted and the disagreement is shown to the founder, who is the only one
    who actually knows which is true.
    """

    newest: ProfileFact
    older: ProfileFact

    def describe(self) -> str:
        return (
            f"{self.newest.kind.value}: {self.newest.value!r} "
            f"(newer) vs {self.older.value!r}"
        )


def recency(at: datetime, now: datetime, half_life_days: float = DEFAULT_HALF_LIFE_DAYS) -> float:
    """Exponential decay, 1.0 at now, 0.5 after one half-life.

    Decay rather than a cutoff: a cliff would make a fact disappear the day it
    crossed some threshold, and nothing about a founder changes on a schedule.
    """
    age_days = max(0.0, (now - at).total_seconds() / 86400.0)
    return 0.5 ** (age_days / half_life_days)


def relevance(task: str, text: str, *, embedder: Embedder | None = None) -> float:
    """How much ``text`` has to do with ``task``, on 0..1."""
    lexical = overlap(task, text)
    if embedder is None:
        return lexical

    task_vector, text_vector = embedder.embed([task, text])
    semantic = cosine(task_vector, text_vector)
    return (1 - _SEMANTIC_SHARE) * lexical + _SEMANTIC_SHARE * semantic


def score_fact(
    fact: ProfileFact,
    task: str,
    *,
    now: datetime,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    embedder: Embedder | None = None,
) -> float:
    return (
        _RELEVANCE_WEIGHT * relevance(task, fact.value, embedder=embedder)
        + _RECENCY_WEIGHT * recency(fact.observed_at, now, half_life_days)
        + _CONFIDENCE_WEIGHT * fact.confidence
    )


def rank_facts(
    facts: Sequence[ProfileFact],
    task: str,
    *,
    now: datetime,
    limit: int | None = None,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    embedder: Embedder | None = None,
) -> list[ProfileFact]:
    """Best facts for this task, best first, superseded ones dropped.

    A task with no words in common with anything still returns facts: recency
    and confidence carry them. A founder's profile is the thing that makes
    advice non-generic, so an empty profile section is close to a failure.
    """
    superseded = _superseded(facts)
    surviving = _without_restatements(fact for fact in facts if fact.id not in superseded)
    ranked = sorted(
        surviving,
        key=lambda fact: (
            score_fact(fact, task, now=now, half_life_days=half_life_days, embedder=embedder),
            fact.observed_at,
        ),
        reverse=True,
    )
    return ranked[:limit] if limit is not None else ranked


def rank_turns(
    turns: Sequence[ConversationTurn],
    task: str,
    *,
    now: datetime,
    limit: int | None = None,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    embedder: Embedder | None = None,
) -> list[ConversationTurn]:
    """Conversation fragments worth recalling, best first.

    Turns carry no confidence — what was said was said — so the weight that
    would have gone there goes to relevance. Old chatter should not outrank a
    fragment about the task at hand.
    """
    ranked = sorted(
        turns,
        key=lambda turn: (
            (_RELEVANCE_WEIGHT + _CONFIDENCE_WEIGHT)
            * relevance(task, turn.body, embedder=embedder)
            + _RECENCY_WEIGHT * recency(turn.created_at, now, half_life_days),
            turn.created_at,
        ),
        reverse=True,
    )
    return ranked[:limit] if limit is not None else ranked


def similarity(left: str, right: str) -> float:
    """Symmetric term overlap, used to tell a contradiction from a new fact."""
    first, second = set(tokenise(left)), set(tokenise(right))
    if not first or not second:
        return 0.0
    return len(first & second) / len(first | second)


def conflicts(facts: Sequence[ProfileFact]) -> list[Conflict]:
    """Contradictions, one per superseded fact, newest first.

    Each older fact is paired with the newest fact it disagrees with, rather
    than with every fact it resembles. Three revisions of a runway figure are
    two contradictions against the current number — not three pairs among
    themselves, which is the same information told in a way nobody can read.
    """
    by_recency = sorted(facts, key=lambda fact: fact.observed_at, reverse=True)
    current: list[ProfileFact] = []
    found: list[Conflict] = []

    for fact in by_recency:
        superseding = next((newer for newer in current if _contradicts(newer, fact)), None)
        if superseding is None:
            current.append(fact)
        else:
            found.append(Conflict(newest=superseding, older=fact))
    return found


def _contradicts(newer: ProfileFact, older: ProfileFact) -> bool:
    """Two facts of one kind saying different things about the same subject."""
    if newer.kind is not older.kind:
        return False
    if newer.value.strip().lower() == older.value.strip().lower():
        # A restated fact is corroboration, not disagreement. The newer row
        # still wins on recency; there is nothing to ask the founder about.
        return False
    return similarity(newer.value, older.value) >= CONFLICT_THRESHOLD


def _without_restatements(facts) -> list[ProfileFact]:
    """Keep the newest row of each repeated fact.

    A founder who says the same thing in two sessions has one fact recorded
    twice. Both rows are kept in storage — provenance is per row — but a slice
    that listed it twice would read as two independent pieces of evidence.
    """
    # Newest wins; where two rows are equally recent the better-sourced one
    # wins, so a founder's own words survive an agent's inference that
    # happened to conclude the same thing on the same day.
    newest_first = sorted(facts, key=lambda fact: (fact.observed_at, fact.confidence), reverse=True)
    seen: set[tuple[str, str]] = set()
    kept = []
    for fact in newest_first:
        key = (fact.kind.value, " ".join(fact.value.lower().split()))
        if key in seen:
            continue
        seen.add(key)
        kept.append(fact)
    return kept


def _superseded(facts: Sequence[ProfileFact]) -> set[uuid.UUID]:
    """Ids of the older half of every conflict.

    Dropped from ranking, never from storage. Showing a specialist both "18
    months of runway" and "4 months of runway" invites it to average them,
    which is the one reading that is certainly wrong.
    """
    return {conflict.older.id for conflict in conflicts(facts)}

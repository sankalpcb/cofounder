"""What the three evidence strengths mean, and what a pile of them adds up to.

Spec section 9.3 left two things open and asked for both during M2: written
criteria so agents classify evidence consistently, and a defined aggregation
over direction x strength so the Critic can point at what drove a verdict.

Both are here rather than in ``memory/``, because both are judgement. The
stores count evidence; this decides what the count is worth.

**The rule that shapes the aggregation.** No pile of anecdotes adds up to a
proof. A weighted total alone cannot express that — with any finite weight,
enough anecdotes eventually outweigh a proof, and a founder with twenty
enthusiastic conversations and zero sales would read as validated. So the
score has two axes that must be consulted together: weight, which says how
much has accumulated, and ``has_proof``, which says whether any of it is the
kind that settles anything. A verdict resting on weight alone is the failure
this module exists to make visible.
"""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from founder.agents.contracts import Direction, Strength

#: What each strength means, in the words a model is given. The fact-kind
#: glossary had to be written for the same reason (see ``FACT_KIND_GLOSSARY``):
#: asked to classify against bare enum values, a real model picked a different
#: one on successive runs. Anything that offers these three choices to a model
#: offers this text with them.
STRENGTH_RUBRIC = (
    "anecdote: one person's report of their own experience — a single interview, "
    "one forum complaint, one person saying they would pay. "
    "signal: an aggregate or an indirect measurement — search volume, a "
    "competitor's published numbers, forty reviews making the same complaint, an "
    "analyst estimate. "
    "proof: a direct measurement of the thing itself — someone paid, someone "
    "signed, an experiment run against a threshold set before it started. "
    "When two fit, choose the weaker: overstating evidence is the expensive error."
)

#: How much one item of each strength contributes. The gaps are wide because
#: the alternative — near-equal weights — lets volume masquerade as quality,
#: and volume is the cheap thing to accumulate.
WEIGHTS: dict[Strength, int] = {
    Strength.ANECDOTE: 1,
    Strength.SIGNAL: 3,
    Strength.PROOF: 9,
}

#: Strongest first. Both ``rows`` and ``describe`` read in this order, so the
#: thing that settles an argument is never buried under the things that don't.
_STRENGTH_ORDER = (Strength.PROOF, Strength.SIGNAL, Strength.ANECDOTE)
_DIRECTION_ORDER = (Direction.SUPPORTS, Direction.REFUTES, Direction.NEUTRAL)

#: The enum values are verbs; a tally needs adjectives. Spelled out rather
#: than derived, because deriving them produced "2 support anecdotes".
_DIRECTION_ADJECTIVE = {
    Direction.SUPPORTS: "supporting",
    Direction.REFUTES: "refuting",
    Direction.NEUTRAL: "neutral",
}


@runtime_checkable
class Weighable(Protocol):
    """Anything carrying a direction and a strength.

    Structural on purpose. ``EvidenceItem`` comes out of the store and
    ``Finding`` comes out of a report; requiring one would mean the Critic and
    Validation could not share a scorer, and two scorers would drift.
    """

    direction: Direction | None
    strength: Strength | None


#: One line of the breakdown: direction, strength, how many, what they weigh.
Row = tuple[Direction, Strength, int, int]


@dataclass(frozen=True)
class EvidenceScore:
    """A weighted tally over direction x strength.

    Deliberately not one number. "11 supporting anecdotes, 2 refuting signals,
    no proof" is a sentence a founder can argue with; 0.62 is not.
    """

    counts: dict[tuple[Direction, Strength], int] = field(default_factory=dict)

    @classmethod
    def over(cls, items: Iterable[Weighable]) -> "EvidenceScore":
        """Tally items, skipping any that decline to say which way they cut.

        A finding with no direction is not neutral evidence — it is an agent
        that did not classify its own work. Counting it as neutral would
        quietly inflate the total with items nobody assessed.
        """
        counts: dict[tuple[Direction, Strength], int] = {}
        for item in items:
            if item.direction is None or item.strength is None:
                continue
            key = (item.direction, item.strength)
            counts[key] = counts.get(key, 0) + 1
        return cls(counts=counts)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def weight(self, direction: Direction) -> int:
        return sum(
            WEIGHTS[strength] * count
            for (way, strength), count in self.counts.items()
            if way is direction
        )

    @property
    def supporting(self) -> int:
        return self.weight(Direction.SUPPORTS)

    @property
    def refuting(self) -> int:
        return self.weight(Direction.REFUTES)

    @property
    def net(self) -> int:
        """Weight for, less weight against. One axis of two — see the module docstring."""
        return self.supporting - self.refuting

    def has_proof(self, direction: Direction) -> bool:
        """Whether anything of proof strength cuts this way.

        The second axis. Consulted alongside weight, never instead of it: this
        is what stops enough anecdotes from reading as a settled question.
        """
        return self.counts.get((direction, Strength.PROOF), 0) > 0

    def rows(self) -> list[Row]:
        """The breakdown, strongest evidence first, empty combinations omitted."""
        return [
            (direction, strength, count, WEIGHTS[strength] * count)
            for direction in _DIRECTION_ORDER
            for strength in _STRENGTH_ORDER
            if (count := self.counts.get((direction, strength), 0))
        ]

    def describe(self) -> str:
        if not self.total:
            return "no evidence gathered yet"

        parts = [
            f"{count} {_DIRECTION_ADJECTIVE[direction]} "
            f"{strength.value}{'s' if count > 1 else ''}"
            for direction, strength, count, _ in self.rows()
        ]
        proof = (
            "no proof either way"
            if not (self.has_proof(Direction.SUPPORTS) or self.has_proof(Direction.REFUTES))
            else f"net weight {self.net:+d}"
        )
        return f"{', '.join(parts)} — {proof}"

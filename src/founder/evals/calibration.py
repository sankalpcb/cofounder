"""The gate between a judge's opinion and a number anybody quotes.

Spec section 6: LLM-as-judge is untrustworthy until calibrated. Hand-label
about twenty outputs per rubric, measure how often the judge agrees, and use
the judge only where it agrees above ~80%. Elsewhere a human stays in the loop
and **no number is reported**.

That last clause is the whole design. The tempting alternative — report the
number with a caveat attached — fails for a reason worth writing down: the
number is the part that gets quoted, pasted into a summary, and compared
against last week's. The caveat is the part that gets dropped. So an
unreportable score does not have a value at all: ``value`` is ``None``, and
there is nothing to quote.

Two gates, not one. Agreement has to clear the threshold, *and* it has to have
been measured over enough outputs to mean anything. Perfect agreement across
three examples is noise, and perfect noise is the most persuasive kind.

Three, once a measurement is stored rather than computed on the spot. An
agreement is evidence about the judge that produced it and about no other, so
a measurement kept on disk can outlive the judge it describes. ``labels.py``
detects that and fills in ``stale_reason``; this module only has to honour it,
which it does by refusing the same way it refuses a thin one.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

#: How often the judge must agree with a human before its scores are believed.
#: Spec section 6 says ~80%; the tolerance is in the "~", not in the check.
AGREEMENT_THRESHOLD = 0.8

#: How many hand-labelled outputs the agreement must be measured over. Spec
#: section 6 says ~20. This is the gate that stops a rubric being declared
#: calibrated on a handful of examples someone happened to have.
MINIMUM_HAND_LABELS = 20

#: Hand label, judge label. Kept as raw pairs rather than as objects: what a
#: calibration needs to know is whether two humans-or-machines said the same
#: word, and anything richer invites the labels drifting apart in structure.
Pair = tuple[str, str]


@dataclass(frozen=True)
class Calibration:
    """How well one judge agrees with a human on one rubric."""

    rubric: str
    pairs: tuple[Pair, ...] = ()
    #: Why these pairs no longer describe the judge in use, if they do not.
    #: Absent for a calibration measured here and now, which is why every
    #: caller that computes one rather than loading one can ignore it.
    stale_reason: str | None = None

    @classmethod
    def over(
        cls, rubric: str, pairs: Iterable[Pair], *, stale_reason: str | None = None
    ) -> "Calibration":
        return cls(rubric=rubric, pairs=tuple(pairs), stale_reason=stale_reason)

    @property
    def agreement(self) -> float:
        """Share of outputs where the judge said what the human said.

        Zero for an empty calibration rather than undefined: a judge nobody
        has checked has demonstrated no agreement, which is what zero means
        here, and the size gate below stops that zero being mistaken for a
        measured disagreement.
        """
        if not self.pairs:
            return 0.0
        return sum(1 for hand, judge in self.pairs if hand == judge) / len(self.pairs)

    @property
    def is_trusted(self) -> bool:
        return (
            self.stale_reason is None
            and len(self.pairs) >= MINIMUM_HAND_LABELS
            and self.agreement >= AGREEMENT_THRESHOLD
        )

    @property
    def disagreements(self) -> list[Pair]:
        """Where judge and human parted. This is what a rubric gets fixed from."""
        return [pair for pair in self.pairs if pair[0] != pair[1]]

    def why_untrusted(self) -> str | None:
        """What stands between this calibration and being believed.

        Staleness is reported ahead of the two gates, and it silences them:
        quoting "agrees 91% of the time" while explaining that the sentence is
        about a judge nobody is running invites the number to be repeated
        without the explanation, which is the failure this whole module exists
        to prevent.
        """
        if self.stale_reason is not None:
            return self.stale_reason
        if len(self.pairs) < MINIMUM_HAND_LABELS:
            return (
                f"calibrated on {len(self.pairs)} hand-labelled outputs, "
                f"and {MINIMUM_HAND_LABELS} are needed before agreement means anything"
            )
        if self.agreement < AGREEMENT_THRESHOLD:
            return (
                f"agrees with a human {self.agreement:.0%} of the time, "
                f"below the {AGREEMENT_THRESHOLD:.0%} needed to be believed"
            )
        return None


@dataclass(frozen=True)
class RubricScore:
    """A tier-4 result, which may turn out not to be a number.

    ``passed`` and ``judged`` are always present because they describe what
    happened. ``value`` is the interpretation, and it exists only when the
    judge behind it has earned one.
    """

    rubric: str
    passed: int
    judged: int
    calibration: Calibration | None = None

    @property
    def is_reportable(self) -> bool:
        return self.calibration is not None and self.calibration.is_trusted

    @property
    def value(self) -> float | None:
        """The share that passed, or ``None`` when nobody should be reading it."""
        if not self.is_reportable or not self.judged:
            return None
        return self.passed / self.judged

    def describe(self) -> str:
        if self.calibration is None:
            return (
                f"{self.rubric}: not scored — this rubric's judge has never been "
                f"calibrated against hand labels, so a human reads the "
                f"{self.judged} outputs"
            )
        if (reason := self.calibration.why_untrusted()) is not None:
            return f"{self.rubric}: not scored — its judge {reason}, so a human reads the {self.judged} outputs"
        return (
            f"{self.rubric}: {self.value:.0%} of {self.judged} "
            f"(judge agrees with a human {self.calibration.agreement:.0%} of the time)"
        )


def measure(rubric: str, hand: Sequence[str], judged: Sequence[str]) -> Calibration:
    """Pair hand labels with judge labels for the same outputs, in order.

    Refuses ragged input rather than zipping to the shorter list: a missing
    label silently drops an output from the measurement, and the outputs a
    judge fails to label are exactly the ones worth counting against it.
    """
    if len(hand) != len(judged):
        raise ValueError(
            f"{rubric}: {len(hand)} hand labels against {len(judged)} judge labels — "
            "every hand-labelled output needs a judge label to be compared with"
        )
    return Calibration.over(rubric, zip(hand, judged))

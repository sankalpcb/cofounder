"""Tier 4: the subjective half of the eval suite, and its leash.

Tiers 1 to 3 are free and mechanical — a schema either validates, a quote
either appears in a page. The qualities that decide whether this system is
worth using are neither. Whether an idea reads as written for *this* founder,
and whether a critique bites, are judgements, and the only thing available to
make them at volume is another model.

Which is why this module is mostly leash. Two rules, both from spec section 6:

1. **The judge never grades a model's own work.** It asks the registry for the
   lane the graded agent was not using, so a Critic that ran contrarian is
   graded by the default lane and not by itself. Today that buys a different
   model rather than a different provider — the same half-satisfied defence
   the Critic documents — and ``test_the_lane_the_judge_picks_really_does_
   resolve_to_a_different_model`` is what fails if the two lanes ever collapse
   onto one model.
2. **No number until the rubric is calibrated.** ``score`` returns a
   ``RubricScore``, and its ``value`` is ``None`` until hand labels say the
   judge agrees with a human. See ``calibration.py`` for why the number is
   withheld entirely rather than caveated.

The scale a judge is offered is closed and glossed, for the reason the fact
kinds and the strength rubric both established: a rule the model cannot see is
a rule it will not follow. An open string field would produce a fourth label
nobody defined, and a fourth label cannot be compared against hand labels that
used the first three — the calibration would be measuring vocabulary drift.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel, Field, create_model

from founder.evals.calibration import Calibration, RubricScore, measure
from founder.models import Capability, Lane, Tier


class Model(Protocol):
    def structured(self, **kwargs): ...


@dataclass(frozen=True)
class Label:
    """One point on a rubric's scale, and what it means."""

    value: str
    meaning: str


@dataclass(frozen=True)
class Rubric:
    """One question, and the closed scale it is answered on.

    ``labels`` runs worst to best and ``passing`` names the bar rather than
    the single acceptable answer, so a scale that later grows a better label
    at the top does not stop counting the ones below it.
    """

    name: str
    question: str
    labels: tuple[Label, ...]
    passing: str

    def __post_init__(self) -> None:
        if self.passing not in self.values:
            raise ValueError(
                f"rubric {self.name!r}: passing label {self.passing!r} is not on its "
                f"own scale ({', '.join(self.values)})"
            )

    @property
    def values(self) -> tuple[str, ...]:
        return tuple(label.value for label in self.labels)

    @property
    def glossary(self) -> str:
        """The scale as the judge is shown it, worst first."""
        return "; ".join(f"{label.value}: {label.meaning}" for label in self.labels)

    def is_pass(self, label: str) -> bool:
        return self.values.index(label) >= self.values.index(self.passing)


SYSTEM_PROMPT = """You are grading one output against one rubric, and nothing else.

Rules:
- Answer only the question you are given, on the scale you are given. Do not \
grade spelling, tone, length or anything else you notice.
- Choose the label that fits, not the one that seems kind. A grader who never \
uses the bottom of the scale has stopped measuring.
- When two labels fit, choose the lower one.
- Say why, quoting the part of the output that decided it. Your reason is read \
by a human who is checking whether you can be trusted at all."""


class Judge:
    """Grade outputs against a rubric, on a model that did not produce them."""

    def __init__(
        self, *, model: Model, calibrations: Mapping[str, Calibration] | None = None
    ) -> None:
        self._model = model
        # Absent by default, which is the honest default: a rubric nobody has
        # hand-labelled is a rubric whose judge has not been checked.
        self._calibrations = dict(calibrations or {})

    @staticmethod
    def grading_lane(graded_lane: Lane) -> Lane:
        """The lane the graded agent was not using.

        Spec section 6 asks for a different provider than the agent under
        judgement. Lanes are how this system expresses "not that one" without
        naming a vendor anywhere outside the registry.
        """
        return Lane.DEFAULT if graded_lane is Lane.CONTRARIAN else Lane.CONTRARIAN

    @staticmethod
    def schema_for(rubric: Rubric) -> type[BaseModel]:
        """The reply type for one rubric, with its scale closed and glossed."""
        return create_model(
            f"{rubric.name}_assessment",
            label=(
                Literal[rubric.values],  # type: ignore[valid-type]
                Field(description=f"your grade. {rubric.glossary}"),
            ),
            reason=(
                str,
                Field(
                    min_length=1,
                    description=(
                        "why that label, quoting the part of the output that decided it"
                    ),
                ),
            ),
        )

    def assess(self, rubric: Rubric, output: str, *, graded_lane: Lane = Lane.DEFAULT):
        """Grade one output. The output is last, because last is what gets worked on."""
        return self._model.structured(
            tier=Tier.STRONG,
            lane=self.grading_lane(graded_lane),
            schema=self.schema_for(rubric),
            system=SYSTEM_PROMPT,
            user=f"Question: {rubric.question}\n\nThe output to grade:\n\n{output}",
            requires={Capability.STRUCTURED_OUTPUT, Capability.LONG_CONTEXT},
        )

    def calibrate(
        self,
        rubric: Rubric,
        samples: Sequence[tuple[str, str]],
        *,
        graded_lane: Lane = Lane.DEFAULT,
    ) -> Calibration:
        """Grade hand-labelled outputs and measure how often the judge agrees.

        ``samples`` is (output, the label a human gave it). The lane argument
        is here rather than defaulted away because calibrating one model and
        then scoring with another measures nothing about the one doing the
        scoring.

        A hand label off the rubric's scale is refused rather than counted as
        a disagreement: a human who typed "meh" against a three-point scale
        has produced a typo, and a typo drags the measured agreement down for
        a reason no amount of rewording the rubric can fix.
        """
        for _, hand in samples:
            if hand not in rubric.values:
                raise ValueError(
                    f"rubric {rubric.name!r}: hand label {hand!r} is not on its scale "
                    f"({', '.join(rubric.values)})"
                )

        judged = [
            self.assess(rubric, output, graded_lane=graded_lane).label for output, _ in samples
        ]
        return measure(rubric.name, [hand for _, hand in samples], judged)

    def score(
        self, rubric: Rubric, outputs: Sequence[str], *, graded_lane: Lane = Lane.DEFAULT
    ) -> RubricScore:
        """Grade a batch, and report a number only if this rubric has earned one."""
        labels = [self.assess(rubric, output, graded_lane=graded_lane).label for output in outputs]
        return RubricScore(
            rubric=rubric.name,
            passed=sum(1 for label in labels if rubric.is_pass(label)),
            judged=len(labels),
            calibration=self._calibrations.get(rubric.name),
        )

"""The tier-4 judge: what it is asked, and what it is never allowed to grade.

Spec section 6. Two rules from the spec shape everything here — the judge runs
on a different model than the agent it grades, and its number goes nowhere
until the rubric is calibrated.
"""

import pytest

from founder.evals.calibration import Calibration, RubricScore
from founder.evals.judge import Judge, Label, Rubric
from founder.models import Lane, Tier, resolve

pytestmark = pytest.mark.tier1

RUBRIC = Rubric(
    name="idea_non_genericity",
    question="Would this proposal read as written for this founder, or for anybody?",
    labels=(
        Label("generic", "would fit any founder"),
        Label("narrowed", "fits a category of founder but not this one"),
        Label("specific", "rests on something only this founder has"),
    ),
    passing="specific",
)


class FakeJudgeModel:
    """Returns a scripted label per call, recording how it was asked."""

    def __init__(self, *labels: str, reason: str = "because"):
        self._labels = list(labels)
        self._reason = reason
        self.calls: list[dict] = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        schema = kwargs["schema"]
        return schema(label=self._labels[len(self.calls) - 1], reason=self._reason)


def test_the_judge_returns_a_label_from_the_rubrics_own_scale():
    judge = Judge(model=FakeJudgeModel("specific"))

    assessment = judge.assess(RUBRIC, "a proposal")

    assert assessment.label == "specific"


def test_the_scale_offered_to_the_judge_is_closed():
    # An open string field invites a fourth label nobody defined, and a fourth
    # label cannot be compared against a hand label that used the first three.
    schema = Judge.schema_for(RUBRIC).model_json_schema()

    assert schema["properties"]["label"]["enum"] == ["generic", "narrowed", "specific"]


def test_every_label_carries_its_meaning_in_the_schema():
    # The lesson the fact kinds and the strength rubric both taught: a rule
    # the model cannot see is a rule it will not follow. Three bare words are
    # not a scale, and a judge guessing at them is not calibratable.
    schema = Judge.schema_for(RUBRIC).model_json_schema()

    description = schema["properties"]["label"]["description"]
    for label in RUBRIC.labels:
        assert label.meaning in description


def test_the_judge_must_say_why():
    schema = Judge.schema_for(RUBRIC).model_json_schema()

    assert "reason" in schema["required"]


def test_the_judge_grades_on_the_strong_tier():
    judge = Judge(model=(model := FakeJudgeModel("specific")))

    judge.assess(RUBRIC, "a proposal")

    assert model.calls[0]["tier"] is Tier.STRONG


def test_the_judge_does_not_grade_on_the_lane_that_produced_the_output():
    # Spec section 6: the judge runs on a different provider than the agent it
    # grades. The Critic already runs contrarian, so grading the Critic on the
    # contrarian lane would be a model marking its own homework.
    judge = Judge(model=(model := FakeJudgeModel("specific", "specific")))

    judge.assess(RUBRIC, "an output", graded_lane=Lane.CONTRARIAN)
    judge.assess(RUBRIC, "an output", graded_lane=Lane.DEFAULT)

    assert model.calls[0]["lane"] is Lane.DEFAULT
    assert model.calls[1]["lane"] is Lane.CONTRARIAN


def test_the_lane_the_judge_picks_really_does_resolve_to_a_different_model():
    # The lane is only a promise; this is the promise being kept. It fails the
    # day both lanes point at one model, which is the alarm worth having.
    graded = resolve(Tier.STRONG, lane=Lane.CONTRARIAN)
    grading = resolve(Tier.STRONG, lane=Judge.grading_lane(Lane.CONTRARIAN))

    assert graded.model_id != grading.model_id


def test_the_output_under_judgement_is_the_last_thing_the_judge_reads():
    judge = Judge(model=(model := FakeJudgeModel("specific")))

    judge.assess(RUBRIC, "the proposal text")

    assert model.calls[0]["user"].rstrip().endswith("the proposal text")


def test_the_question_is_put_to_the_judge():
    judge = Judge(model=(model := FakeJudgeModel("specific")))

    judge.assess(RUBRIC, "a proposal")

    assert RUBRIC.question in model.calls[0]["user"] + model.calls[0]["system"]


def test_scoring_counts_the_outputs_that_reached_the_passing_label():
    judge = Judge(model=FakeJudgeModel("specific", "generic", "narrowed", "specific"))

    score = judge.score(RUBRIC, ["a", "b", "c", "d"])

    assert (score.passed, score.judged) == (2, 4)


def test_a_score_carries_the_calibration_for_its_rubric():
    calibration = Calibration.over(RUBRIC.name, [("specific", "specific")] * 20)
    judge = Judge(model=FakeJudgeModel("specific"), calibrations={RUBRIC.name: calibration})

    score = judge.score(RUBRIC, ["a"])

    assert score.value == 1.0


def test_a_score_for_a_rubric_nobody_calibrated_is_not_a_number():
    # The default, and the state the system actually ships in: no hand labels
    # have been collected, so no tier-4 number is reportable yet.
    judge = Judge(model=FakeJudgeModel("specific"))

    score = judge.score(RUBRIC, ["a"])

    assert isinstance(score, RubricScore)
    assert score.value is None


def test_a_rubric_whose_passing_label_is_not_on_its_scale_is_rejected():
    with pytest.raises(ValueError, match="passing"):
        Rubric(
            name="broken",
            question="?",
            labels=(Label("generic", "x"), Label("specific", "y")),
            passing="excellent",
        )


def test_a_label_at_or_above_the_passing_one_counts_as_a_pass():
    # The scale is ordered worst to best, so "passing" names a bar rather than
    # a single acceptable answer. A rubric that later grows a fourth, better
    # label should not stop counting it.
    assert not RUBRIC.is_pass("narrowed")
    assert RUBRIC.is_pass("specific")

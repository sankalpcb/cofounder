"""The rubrics tier 4 grades on, and the act of calibrating a judge against a human."""

import pytest

from founder.evals.judge import Judge
from founder.evals.rubrics import CALIBRATIONS, CRITIQUE_SUBSTANCE, IDEA_NON_GENERICITY, RUBRICS

pytestmark = pytest.mark.tier1


class AgreeableJudgeModel:
    """Answers with scripted labels, in order."""

    def __init__(self, *labels: str):
        self._labels = list(labels)
        self.calls: list[dict] = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        return kwargs["schema"](label=self._labels[len(self.calls) - 1], reason="because")


def test_the_two_rubrics_the_spec_names_are_the_two_that_exist():
    # Spec section 6: "subjective quality: idea non-genericity, critique
    # substance". A rubric nobody named is a rubric nobody will hand-label.
    assert set(RUBRICS) == {IDEA_NON_GENERICITY.name, CRITIQUE_SUBSTANCE.name}


@pytest.mark.parametrize("rubric", [IDEA_NON_GENERICITY, CRITIQUE_SUBSTANCE])
def test_no_label_is_left_as_a_bare_word(rubric):
    # Every scale offered to a model carries the meaning of each choice. The
    # fact kinds cost a live run by not doing this, and the strength rubric
    # was written because of it.
    for label in rubric.labels:
        assert len(label.meaning.split()) >= 3
        assert label.meaning.lower() != label.value.lower()


@pytest.mark.parametrize("rubric", [IDEA_NON_GENERICITY, CRITIQUE_SUBSTANCE])
def test_the_worst_label_on_each_scale_is_the_failure_mode_it_grades(rubric):
    # The scale runs worst to best, and its bottom is the named failure mode
    # from section 4 — generic slop, and a sycophantic critique. A scale whose
    # bottom is merely "weak" cannot report that the failure happened.
    assert not rubric.is_pass(rubric.values[0])


def test_no_rubric_is_calibrated_yet_and_the_registry_says_so():
    # The honest shipping state: no hand labels have been collected, so every
    # tier-4 score is unreportable. This is a fact about the repository, not a
    # limitation of the machinery — dropping labels in flips it.
    assert CALIBRATIONS == {}


def test_every_calibration_on_file_names_a_rubric_that_exists():
    # The check that survives the test above: labels filed under a misspelled
    # rubric would silently never be found, and the judge would look
    # uncalibrated forever.
    assert set(CALIBRATIONS) <= set(RUBRICS)


def test_calibrating_compares_the_judges_labels_against_the_humans():
    samples = [("output", "specific")] * 18 + [("output", "generic")] * 2
    judge = Judge(model=AgreeableJudgeModel(*(["specific"] * 20)))

    calibration = judge.calibrate(IDEA_NON_GENERICITY, samples)

    assert calibration.agreement == 0.9
    assert calibration.is_trusted


def test_a_calibration_run_grades_on_the_same_lane_the_real_run_would():
    # Calibrating one model and then scoring with another measures nothing.
    from founder.models import Lane

    judge = Judge(model=(model := AgreeableJudgeModel("boilerplate")))

    judge.calibrate(CRITIQUE_SUBSTANCE, [("output", "boilerplate")], graded_lane=Lane.CONTRARIAN)

    assert model.calls[0]["lane"] is Lane.DEFAULT


def test_a_hand_label_that_is_not_on_the_scale_is_rejected():
    # A human labelling "meh" against a three-point scale produces a
    # disagreement that is really a typo, and drags the measured agreement
    # down for a reason the rubric cannot be fixed to address.
    judge = Judge(model=AgreeableJudgeModel("specific"))

    with pytest.raises(ValueError, match="meh"):
        judge.calibrate(IDEA_NON_GENERICITY, [("output", "meh")])

"""The rubrics tier 4 grades on, and the act of calibrating a judge against a human."""

import pytest

from founder.evals.judge import Judge
from founder.evals.labels import LabelBook, Measurement
from founder.evals.rubrics import (
    CRITIQUE_SUBSTANCE,
    GRADED_LANE,
    IDEA_NON_GENERICITY,
    PITCH_HONESTY,
    RUBRICS,
    calibrations,
    judge_fingerprint,
)

pytestmark = pytest.mark.tier1


class AgreeableJudgeModel:
    """Answers with scripted labels, in order."""

    def __init__(self, *labels: str):
        self._labels = list(labels)
        self.calls: list[dict] = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        return kwargs["schema"](label=self._labels[len(self.calls) - 1], reason="because")


def test_only_rubrics_a_spec_names_exist():
    # Spec section 6: "subjective quality: idea non-genericity, critique
    # substance". Spec P10 adds pitch honesty. A rubric nobody named is a
    # rubric nobody will hand-label, and an unlabelled rubric is a tier-4 score
    # that can never be reported.
    assert set(RUBRICS) == {
        IDEA_NON_GENERICITY.name,
        CRITIQUE_SUBSTANCE.name,
        PITCH_HONESTY.name,
    }


def test_every_rubric_says_which_lane_the_graded_agent_ran_on():
    # Missing here is silent: the judge would grade an agent with the very
    # model that agent used, and nothing downstream would notice.
    assert set(GRADED_LANE) == set(RUBRICS)


@pytest.mark.parametrize("rubric", [IDEA_NON_GENERICITY, CRITIQUE_SUBSTANCE, PITCH_HONESTY])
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


def test_a_rubric_with_no_corpus_on_disk_is_not_calibrated(tmp_path):
    # The state this repository ships in, now expressed as a fact about the
    # corpus rather than about a dict literal: no labels filed, so every
    # tier-4 score is unreportable. Filing labels flips it, with no code edit.
    assert calibrations(tmp_path) == {}


def test_a_measured_corpus_shows_up_as_that_rubrics_calibration(tmp_path):
    fingerprint = judge_fingerprint(IDEA_NON_GENERICITY)
    LabelBook(rubric=IDEA_NON_GENERICITY.name).measured(
        Measurement(
            pairs=tuple([("specific", "specific")] * 20),
            judge=fingerprint,
            measured_at=__import__("datetime").datetime.now(),
        )
    ).save(tmp_path)

    found = calibrations(tmp_path)

    assert set(found) == {IDEA_NON_GENERICITY.name}
    assert found[IDEA_NON_GENERICITY.name].is_trusted


def test_every_calibration_found_names_a_rubric_that_exists(tmp_path):
    # Labels filed under a misspelled rubric are never found, and the judge
    # looks uncalibrated forever with nothing to show why.
    assert set(calibrations(tmp_path)) <= set(RUBRICS)


def test_the_judge_grading_a_contrarian_agent_is_fingerprinted_as_a_different_judge():
    # Grading Ideation and grading a Critic that ran contrarian are done by
    # different models, so one's calibration is not evidence about the other.
    from founder.models import Lane

    assert (
        judge_fingerprint(CRITIQUE_SUBSTANCE, Lane.DEFAULT).model_id
        != judge_fingerprint(CRITIQUE_SUBSTANCE, Lane.CONTRARIAN).model_id
    )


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

"""The gate that stands between a judge's opinion and a reported number.

Spec section 6: hand-label ~20 outputs per rubric, measure agreement, and use
the judge only where it agrees above ~80%. Elsewhere a human stays in the loop
and **no number is reported** — which is the part with teeth, and the part
these tests pin.
"""

import pytest

from founder.evals.calibration import (
    AGREEMENT_THRESHOLD,
    MINIMUM_HAND_LABELS,
    Calibration,
    RubricScore,
)

pytestmark = pytest.mark.tier1


def pairs(agreeing: int, disagreeing: int) -> list[tuple[str, str]]:
    """Hand label, judge label — matching for the first n, differing after."""
    return [("specific", "specific")] * agreeing + [("generic", "specific")] * disagreeing


def a_calibration(agreeing: int = MINIMUM_HAND_LABELS, disagreeing: int = 0) -> Calibration:
    return Calibration.over("idea_non_genericity", pairs(agreeing, disagreeing))


def test_agreement_is_the_share_of_outputs_the_judge_labelled_as_the_human_did():
    assert a_calibration(agreeing=15, disagreeing=5).agreement == 0.75


def test_a_judge_that_agrees_above_the_threshold_on_enough_labels_is_trusted():
    assert a_calibration(agreeing=18, disagreeing=2).is_trusted


def test_a_judge_that_agrees_below_the_threshold_is_not_trusted():
    assert not a_calibration(agreeing=15, disagreeing=5).is_trusted


def test_perfect_agreement_on_too_few_labels_is_not_trusted():
    # The ~20 in the spec is not decoration. Agreement measured over three
    # outputs is noise, and perfect noise is the most persuasive kind.
    perfect_but_thin = a_calibration(agreeing=3)

    assert perfect_but_thin.agreement == 1.0
    assert not perfect_but_thin.is_trusted


def test_a_calibration_over_nothing_is_not_trusted_and_does_not_divide_by_zero():
    empty = Calibration.over("idea_non_genericity", [])

    assert empty.agreement == 0.0
    assert not empty.is_trusted


def test_the_outputs_the_judge_got_wrong_are_kept():
    # A failed calibration is a thing to read, not just a number to fail on:
    # the disagreements are where the rubric's wording gets fixed.
    calibration = Calibration.over(
        "idea_non_genericity", [("generic", "specific"), ("specific", "specific")]
    )

    assert calibration.disagreements == [("generic", "specific")]


def test_a_calibration_marked_stale_is_not_trusted_however_well_it_agreed():
    # Set by labels.py when a stored measurement turns out to describe a judge
    # that is no longer the one running. Perfect agreement about a model
    # nobody calls is not a reason to believe the model they do call.
    stale = Calibration.over(
        "idea_non_genericity",
        pairs(MINIMUM_HAND_LABELS, 0),
        stale_reason="the judge moved",
    )

    assert stale.agreement == 1.0
    assert not stale.is_trusted
    assert stale.why_untrusted() == "the judge moved"


def test_a_score_from_a_trusted_judge_reports_its_number():
    score = RubricScore(rubric="idea_non_genericity", passed=6, judged=10, calibration=a_calibration())

    assert score.value == 0.6
    assert score.is_reportable


def test_a_score_from_an_untrusted_judge_reports_no_number_at_all():
    # The spec's own words. Returning the number alongside a warning would be
    # the same thing as reporting it: the number is what gets quoted later.
    score = RubricScore(
        rubric="idea_non_genericity",
        passed=6,
        judged=10,
        calibration=a_calibration(agreeing=10, disagreeing=10),
    )

    assert score.value is None
    assert not score.is_reportable


def test_a_score_from_a_judge_nobody_calibrated_reports_no_number_either():
    # The default state. A rubric that has never been checked against a human
    # is not a rubric that agrees with one.
    score = RubricScore(rubric="idea_non_genericity", passed=6, judged=10, calibration=None)

    assert score.value is None


def test_an_unreportable_score_says_which_gate_it_failed():
    uncalibrated = RubricScore(rubric="r", passed=6, judged=10, calibration=None)
    thin = RubricScore(rubric="r", passed=6, judged=10, calibration=a_calibration(agreeing=4))
    disagreeing = RubricScore(
        rubric="r", passed=6, judged=10, calibration=a_calibration(agreeing=10, disagreeing=10)
    )

    assert "never been calibrated" in uncalibrated.describe()
    assert f"{MINIMUM_HAND_LABELS}" in thin.describe()
    assert f"{AGREEMENT_THRESHOLD:.0%}" in disagreeing.describe()


def test_a_reportable_score_describes_itself_with_the_agreement_behind_it():
    # The number and its warrant travel together, so a score quoted out of
    # context still carries what makes it worth quoting.
    score = RubricScore(rubric="r", passed=6, judged=10, calibration=a_calibration(agreeing=19, disagreeing=1))

    described = score.describe()

    assert "60%" in described
    assert "95%" in described

"""The hand-labelled corpus, and the judge each measurement is evidence about.

Spec section 6 gates every tier-4 number on ~20 hand labels per rubric. These
tests pin the two things that make those labels worth having: that filing them
is safe to abandon halfway, and that a measurement taken against one judge is
never quietly reused for another.
"""

from datetime import datetime, timezone

import pytest

from founder.evals.calibration import MINIMUM_HAND_LABELS
from founder.evals.judge import Label, Rubric
from founder.evals.labels import (
    Entry,
    JudgeFingerprint,
    LabelBook,
    LabelError,
    Measurement,
    collect_into,
)

pytestmark = pytest.mark.tier1

RUBRIC = Rubric(
    name="idea_non_genericity",
    question="Does this rest on something particular to this founder?",
    labels=(
        Label("generic", "would fit any founder"),
        Label("narrowed", "fits a category of founder"),
        Label("specific", "rests on something this founder has"),
    ),
    passing="specific",
)

NOW = datetime(2026, 8, 16, tzinfo=timezone.utc)


def a_fingerprint(model_id: str = "openai/muse-spark-1.2") -> JudgeFingerprint:
    return JudgeFingerprint.of(RUBRIC, model_id)


def a_book(outputs: int = 1) -> LabelBook:
    book = LabelBook(rubric=RUBRIC.name)
    for index in range(outputs):
        book = book.collect(f"proposal {index}", produced_by="founder ideate", at=NOW)
    return book


# -- collecting -----------------------------------------------------------


def test_a_collected_output_arrives_unlabelled_and_carries_where_it_came_from():
    book = a_book()

    assert len(book.unlabelled) == 1
    assert book.unlabelled[0].produced_by == "founder ideate"
    assert book.unlabelled[0].label is None


def test_collecting_the_same_output_twice_does_not_count_it_twice():
    # Re-running a command over an unchanged store produces identical text. A
    # corpus that counted it twice would reach the gate on a repeated
    # keystroke rather than on twenty human judgements.
    book = a_book().collect("proposal 0", produced_by="founder ideate", at=NOW)

    assert len(book.entries) == 1


def test_collecting_a_different_output_does_count():
    assert len(a_book(outputs=3).entries) == 3


# -- labelling ------------------------------------------------------------


def test_labelling_records_the_label_and_moves_the_entry_out_of_the_queue():
    book = a_book().label("proposal 0", "specific", scale=RUBRIC.values, at=NOW)

    assert book.unlabelled == ()
    assert book.labelled[0].label == "specific"
    assert book.labelled[0].labelled_at == NOW


def test_a_label_that_is_not_on_the_scale_is_refused():
    # The same rule Judge.calibrate applies to hand labels. A typo counted as
    # a disagreement drags agreement down for a reason no rewording can fix.
    with pytest.raises(LabelError, match="not on this rubric's scale"):
        a_book().label("proposal 0", "meh", scale=RUBRIC.values)


def test_labelling_an_output_nobody_collected_is_refused():
    with pytest.raises(LabelError, match="not in this corpus"):
        a_book().label("an output from somewhere else", "specific", scale=RUBRIC.values)


def test_the_labelled_entries_come_out_shaped_the_way_the_judge_takes_them():
    book = a_book(outputs=2).label("proposal 0", "generic", scale=RUBRIC.values)

    assert book.samples == [("proposal 0", "generic")]


# -- persistence ----------------------------------------------------------


def test_a_corpus_survives_being_written_and_read_back(tmp_path):
    book = a_book(outputs=2).label("proposal 1", "narrowed", scale=RUBRIC.values, at=NOW)
    book.save(tmp_path)

    reloaded = LabelBook.load(RUBRIC.name, tmp_path)

    assert reloaded.samples == [("proposal 1", "narrowed")]
    assert len(reloaded.unlabelled) == 1
    assert reloaded.entries[0].collected_at == NOW


def test_a_rubric_nobody_has_collected_for_loads_as_an_empty_corpus(tmp_path):
    # The starting state, not an error: the first collect writes the file.
    assert LabelBook.load("idea_non_genericity", tmp_path).entries == ()


def test_every_label_is_on_disk_before_the_next_one_is_asked_for(tmp_path):
    # What makes an abandoned labelling session keep what it filed. Ctrl-D at
    # the third output has to leave the first two labelled.
    book = a_book(outputs=3)
    book.save(tmp_path)

    book = book.label("proposal 0", "specific", scale=RUBRIC.values)
    book.save(tmp_path)
    book = book.label("proposal 1", "generic", scale=RUBRIC.values)
    book.save(tmp_path)
    # ...and then the session dies here, before proposal 2.

    assert len(LabelBook.load(RUBRIC.name, tmp_path).labelled) == 2


def test_collect_into_loads_appends_and_saves_in_one_call(tmp_path):
    collect_into(RUBRIC.name, "a proposal", produced_by="founder ideate", root=tmp_path)
    collect_into(RUBRIC.name, "another proposal", produced_by="founder ideate", root=tmp_path)

    assert len(LabelBook.load(RUBRIC.name, tmp_path).unlabelled) == 2


# -- what a measurement is evidence about ---------------------------------


def a_measurement(
    fingerprint: JudgeFingerprint | None = None, agreeing: int = MINIMUM_HAND_LABELS
) -> Measurement:
    return Measurement(
        pairs=tuple([("specific", "specific")] * agreeing),
        judge=fingerprint or a_fingerprint(),
        measured_at=NOW,
    )


def test_a_measurement_taken_against_the_current_judge_is_trusted():
    book = a_book().measured(a_measurement())

    assert book.calibration(a_fingerprint()).is_trusted


def test_a_rubric_that_has_never_been_measured_has_no_calibration_at_all():
    # Distinct from "measured and not trusted": nobody has run the judge over
    # these labels, which is a different problem with a different fix.
    assert a_book().calibration(a_fingerprint()) is None


def test_a_measurement_taken_against_a_different_model_is_not_trusted():
    book = a_book().measured(a_measurement(a_fingerprint("openai/muse-spark-1.1")))

    calibration = book.calibration(a_fingerprint("openai/muse-spark-1.2"))

    assert not calibration.is_trusted
    assert "muse-spark-1.1" in calibration.why_untrusted()
    assert "muse-spark-1.2" in calibration.why_untrusted()


def test_rewording_the_scale_invalidates_the_measurement_taken_against_it():
    # The most likely repair after reading a disagreement is sharpening a
    # label's wording — which silently changes what the old agreement counted.
    book = a_book().measured(a_measurement())
    sharpened = Rubric(
        name=RUBRIC.name,
        question=RUBRIC.question,
        labels=(
            Label("generic", "would fit any founder, and would survive deleting every fact"),
            Label("narrowed", "fits a category of founder"),
            Label("specific", "rests on something this founder has"),
        ),
        passing="specific",
    )

    calibration = book.calibration(JudgeFingerprint.of(sharpened, "openai/muse-spark-1.2"))

    assert not calibration.is_trusted
    assert "wording" in calibration.why_untrusted()


def test_a_stale_measurement_does_not_quote_its_agreement_as_the_reason():
    # 100% agreement about a judge nobody is running is the most persuasive
    # number in the file, and repeating it invites it to be repeated again
    # without the sentence explaining it is void.
    book = a_book().measured(a_measurement(a_fingerprint("openai/muse-spark-1.1")))

    calibration = book.calibration(a_fingerprint("openai/muse-spark-1.2"))

    assert calibration.agreement == 1.0
    assert "100%" not in calibration.why_untrusted()


def test_a_measurement_that_cannot_be_checked_against_any_judge_is_not_trusted():
    # No resolvable judge is not evidence that the stored one still applies.
    assert not a_book().measured(a_measurement()).calibration(None).is_trusted


def test_a_measurement_survives_being_written_and_read_back(tmp_path):
    a_book().measured(a_measurement(agreeing=7)).save(tmp_path)

    reloaded = LabelBook.load(RUBRIC.name, tmp_path)

    assert reloaded.measurement.judge == a_fingerprint()
    assert len(reloaded.measurement.pairs) == 7
    assert reloaded.measurement.pairs[0] == ("specific", "specific")


def test_a_thin_measurement_against_the_current_judge_still_fails_the_size_gate():
    # Staleness is an extra gate, not a replacement for the two already there.
    calibration = a_book().measured(a_measurement(agreeing=3)).calibration(a_fingerprint())

    assert not calibration.is_trusted
    assert str(MINIMUM_HAND_LABELS) in calibration.why_untrusted()


def test_an_entry_knows_whether_it_has_been_labelled():
    assert not Entry(output="o", produced_by="p", collected_at=NOW).is_labelled

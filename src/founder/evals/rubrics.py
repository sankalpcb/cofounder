"""The two things tier 4 grades, and the hand labels that would let it.

Spec section 6 names them: idea non-genericity, and critique substance. Both
are the subjective face of a failure mode section 4 already names structurally
— generic slop, and sycophancy — which is why each scale bottoms out at that
failure rather than at a vague "weak". A scale whose worst label is "could be
better" cannot report that the thing the design exists to prevent has happened.

**Whether anything here is calibrated is now a question about the corpus on
disk rather than about this file.** ``calibrations`` reads
``calibration/<rubric>.json``, which is where ``labels.py`` files hand labels
and the measurement taken against them. With no corpus it returns nothing, so
every tier-4 score is unreportable — ``RubricScore.value`` is ``None`` and the
describe line says a human should read the outputs instead. That remains the
correct state until somebody labels twenty outputs per rubric; what has
changed is that there is now a way to do it, and the gate opens by filing
labels rather than by editing code.
"""

from collections.abc import Mapping
from pathlib import Path

from founder.evals.calibration import Calibration
from founder.evals.judge import Judge, Label, Rubric
from founder.evals.labels import JudgeFingerprint, LabelBook
from founder.models import Lane, Tier, resolve

#: Ideation's failure mode is generic slop (spec section 4.1). The type system
#: already forces a proposal to point at a real profile fact; this asks the
#: question the pointer cannot: is the *reasoning* about that fact specific, or
#: would it survive swapping the fact out?
IDEA_NON_GENERICITY = Rubric(
    name="idea_non_genericity",
    question=(
        "Does this proposal rest on something particular to this founder, or would "
        "it read the same way sent to any founder?"
    ),
    labels=(
        Label(
            "generic",
            "would fit any founder — the reasoning survives deleting every fact about this one",
        ),
        Label(
            "narrowed",
            "fits a category of founder, technical or in-industry, but not this person in particular",
        ),
        Label(
            "specific",
            "rests on something this founder has and most do not, and would collapse without it",
        ),
    ),
    passing="specific",
)

#: The Critic's failure mode is sycophancy (spec section 4.6), and its ordinary
#: shape is not praise — it is a critique made of risks that apply to every
#: startup, which costs nothing to write and can never be wrong.
CRITIQUE_SUBSTANCE = Rubric(
    name="critique_substance",
    question=(
        "Do these flaws follow from this idea's own mechanics and evidence, or are "
        "they risks that apply to any startup?"
    ),
    labels=(
        Label(
            "boilerplate",
            "generic startup risk — distribution is hard, execution matters, incumbents exist",
        ),
        Label(
            "specific",
            "flaws that follow from this idea's own mechanics, market or evidence log",
        ),
        Label(
            "decisive",
            "specific, and it takes a position that the stated evidence could actually overturn",
        ),
    ),
    passing="specific",
)

#: Pitch's failure mode is the fundable-looking deck (spec P7.1). The type
#: system already stops Pitch minting a finding; this asks what the types
#: cannot: having *called* something an assumption, did it then say anything
#: that could turn out to be false? A falsifier of "if the market changes" is
#: the shape sycophancy takes when it has been forced to label itself.
#:
#: The scale bottoms out at a slide whose guesses read as facts, because that
#: is the failure — not a thin slide. A slide carrying only assumptions and
#: saying so is the honest answer for an idea nobody has funded yet, and it
#: scores well here.
PITCH_HONESTY = Rubric(
    name="pitch_honesty",
    question=(
        "Does this slide keep what it knows apart from what it assumes, and is each "
        "assumption stated so that it could turn out to be wrong?"
    ),
    labels=(
        Label(
            "asserted",
            "guesses read as facts — an assumption phrased as a finding, or a gap the "
            "founder must fill that has been filled with a plausible invention",
        ),
        Label(
            "labelled",
            "the line is drawn, but a falsifier is unfalsifiable — 'if the market "
            "changes', 'if we execute badly' — so nothing could ever disprove it",
        ),
        Label(
            "falsifiable",
            "every assumption names a specific, countable observation that would kill "
            "it, and nothing unsourced is dressed as evidence",
        ),
    ),
    passing="falsifiable",
)

RUBRICS = {
    rubric.name: rubric
    for rubric in (IDEA_NON_GENERICITY, CRITIQUE_SUBSTANCE, PITCH_HONESTY)
}

#: Which lane the agent this rubric grades actually ran on. Kept here rather
#: than left to each caller because getting it wrong is silent: the judge
#: would grade a Critic with the very model the Critic used, which is the
#: correlated blind spot spec 4.6 exists to avoid, and nothing downstream
#: would notice. Ideation runs on the default lane; the Critic is the one
#: agent that asks for the contrarian one.
GRADED_LANE = {
    IDEA_NON_GENERICITY.name: Lane.DEFAULT,
    CRITIQUE_SUBSTANCE.name: Lane.CONTRARIAN,
    # Pitch runs on the default lane, like Ideation.
    PITCH_HONESTY.name: Lane.DEFAULT,
}


def judge_fingerprint(rubric: Rubric, graded_lane: Lane | None = None) -> JudgeFingerprint:
    """Fingerprint the judge that would grade ``rubric`` right now.

    The lane matters and is not an implementation detail: the judge asks for
    whichever lane the graded agent was *not* using, so grading a Critic that
    ran contrarian is done by a different model than grading Ideation. A
    calibration measured while grading one is not evidence about the other,
    and threading the lane through here is what makes that visible rather than
    letting one rubric's number be reused for the other's judge.
    """
    lane = GRADED_LANE[rubric.name] if graded_lane is None else graded_lane
    model_id = resolve(Tier.STRONG, lane=Judge.grading_lane(lane)).model_id
    return JudgeFingerprint.of(rubric, model_id)


def fingerprints() -> dict[str, JudgeFingerprint]:
    """The judge behind each rubric today, for comparing against what is stored."""
    return {name: judge_fingerprint(rubric) for name, rubric in RUBRICS.items()}


def calibrations(root: Path | None = None) -> dict[str, Calibration]:
    """Every rubric's stored calibration, marked stale where the judge has moved.

    A rubric nobody has measured is absent rather than present-and-empty, so
    ``RubricScore`` can keep telling "never calibrated" apart from "calibrated
    and not trusted" — different problems with different fixes.
    """
    found: dict[str, Calibration] = {}
    for name, rubric in RUBRICS.items():
        calibration = LabelBook.load(name, root).calibration(judge_fingerprint(rubric))
        if calibration is not None:
            found[name] = calibration
    return found


def books(root: Path | None = None) -> Mapping[str, LabelBook]:
    """Every rubric's corpus, for the commands that report progress towards the gate."""
    return {name: LabelBook.load(name, root) for name in RUBRICS}

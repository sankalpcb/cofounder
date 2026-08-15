"""The two things tier 4 grades, and the hand labels that would let it.

Spec section 6 names them: idea non-genericity, and critique substance. Both
are the subjective face of a failure mode section 4 already names structurally
— generic slop, and sycophancy — which is why each scale bottoms out at that
failure rather than at a vague "weak". A scale whose worst label is "could be
better" cannot report that the thing the design exists to prevent has happened.

**Nothing here is calibrated.** ``CALIBRATIONS`` is empty because no outputs
have been hand-labelled yet, so every tier-4 score this system can produce is
unreportable — ``RubricScore.value`` is ``None`` and the describe line says a
human should read the outputs instead. That is the correct state, not a gap
waiting on more code: the machinery is complete and the gate is closed because
the twenty labels per rubric do not exist. Filing them opens it.
"""

from founder.evals.calibration import Calibration
from founder.evals.judge import Label, Rubric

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

RUBRICS = {rubric.name: rubric for rubric in (IDEA_NON_GENERICITY, CRITIQUE_SUBSTANCE)}

#: Rubric name to the agreement measured against hand labels. Empty until
#: somebody sits down with twenty outputs per rubric. See the module docstring.
CALIBRATIONS: dict[str, Calibration] = {}

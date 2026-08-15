import uuid
from datetime import datetime, timezone

import pytest

from founder.agents.contracts import Direction, Strength
from founder.agents.evidence import STRENGTH_RUBRIC, WEIGHTS, EvidenceScore
from founder.memory.records import EvidenceItem

pytestmark = pytest.mark.tier1


def an_item(direction: Direction, strength: Strength, claim: str = "c") -> EvidenceItem:
    return EvidenceItem(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        idea_id=uuid.uuid4(),
        claim=claim,
        direction=direction,
        strength=strength,
        gathered_by="market_research",
        gathered_at=datetime.now(timezone.utc),
    )


def test_the_rubric_defines_all_three_strengths():
    # Five bare enum values were not a taxonomy for fact kinds, and three bare
    # ones are not a taxonomy for evidence either. Spec section 9.3 asks for
    # written criteria so agents classify consistently.
    for strength in Strength:
        assert strength.value in STRENGTH_RUBRIC


def test_strength_weights_increase_with_strength():
    assert WEIGHTS[Strength.ANECDOTE] < WEIGHTS[Strength.SIGNAL] < WEIGHTS[Strength.PROOF]


def test_an_empty_score_says_so_rather_than_reporting_zero():
    score = EvidenceScore.over([])

    assert score.total == 0
    assert score.describe() == "no evidence gathered yet"


def test_weight_accumulates_by_direction():
    score = EvidenceScore.over(
        [
            an_item(Direction.SUPPORTS, Strength.ANECDOTE),
            an_item(Direction.SUPPORTS, Strength.SIGNAL),
            an_item(Direction.REFUTES, Strength.PROOF),
        ]
    )

    assert score.supporting == WEIGHTS[Strength.ANECDOTE] + WEIGHTS[Strength.SIGNAL]
    assert score.refuting == WEIGHTS[Strength.PROOF]


def test_neutral_evidence_counts_toward_the_total_but_neither_side():
    score = EvidenceScore.over(
        [an_item(Direction.NEUTRAL, Strength.PROOF), an_item(Direction.SUPPORTS, Strength.ANECDOTE)]
    )

    assert score.total == 2
    assert score.refuting == 0
    assert score.supporting == WEIGHTS[Strength.ANECDOTE]


def test_no_pile_of_anecdotes_counts_as_proof():
    # The point of the whole rubric. Ten people saying they would buy is not
    # one person buying, and a weighted total alone would eventually say it is.
    score = EvidenceScore.over([an_item(Direction.SUPPORTS, Strength.ANECDOTE) for _ in range(20)])

    assert score.supporting > WEIGHTS[Strength.PROOF]
    assert not score.has_proof(Direction.SUPPORTS)


def test_proof_is_recognised_when_it_is_actually_present():
    score = EvidenceScore.over([an_item(Direction.SUPPORTS, Strength.PROOF)])

    assert score.has_proof(Direction.SUPPORTS)
    assert not score.has_proof(Direction.REFUTES)


def test_net_is_supporting_weight_less_refuting_weight():
    score = EvidenceScore.over(
        [an_item(Direction.SUPPORTS, Strength.SIGNAL), an_item(Direction.REFUTES, Strength.ANECDOTE)]
    )

    assert score.net == WEIGHTS[Strength.SIGNAL] - WEIGHTS[Strength.ANECDOTE]


def test_rows_break_the_tally_down_rather_than_hiding_it():
    # Spec section 9.3: a weighted tally, not a single opaque number, so the
    # founder can see what drives a verdict.
    score = EvidenceScore.over(
        [
            an_item(Direction.SUPPORTS, Strength.ANECDOTE),
            an_item(Direction.SUPPORTS, Strength.ANECDOTE),
            an_item(Direction.REFUTES, Strength.SIGNAL),
        ]
    )

    assert score.rows() == [
        (Direction.SUPPORTS, Strength.ANECDOTE, 2, 2 * WEIGHTS[Strength.ANECDOTE]),
        (Direction.REFUTES, Strength.SIGNAL, 1, WEIGHTS[Strength.SIGNAL]),
    ]


def test_rows_are_ordered_strongest_evidence_first():
    score = EvidenceScore.over(
        [an_item(Direction.SUPPORTS, Strength.ANECDOTE), an_item(Direction.SUPPORTS, Strength.PROOF)]
    )

    assert [row[1] for row in score.rows()] == [Strength.PROOF, Strength.ANECDOTE]


def test_describe_names_the_counts_a_founder_can_argue_with():
    score = EvidenceScore.over(
        [
            an_item(Direction.SUPPORTS, Strength.ANECDOTE),
            an_item(Direction.SUPPORTS, Strength.ANECDOTE),
            an_item(Direction.REFUTES, Strength.SIGNAL),
        ]
    )

    described = score.describe()

    assert "2 supporting anecdote" in described
    assert "1 refuting signal" in described
    assert "no proof" in described


def test_a_score_can_be_taken_over_report_findings_too():
    # Validation scores a report it just produced; the Critic scores the
    # evidence log. Both are direction-and-strength pairs, so both work here.
    from founder.agents.contracts import Citation, Finding

    finding = Finding(
        claim="x",
        citations=[Citation(source_id=uuid.uuid4(), quote="q")],
        direction=Direction.REFUTES,
        strength=Strength.PROOF,
    )

    assert EvidenceScore.over([finding]).refuting == WEIGHTS[Strength.PROOF]


def test_findings_with_no_direction_are_ignored_rather_than_guessed_at():
    from founder.agents.contracts import Citation, Finding

    finding = Finding(claim="x", citations=[Citation(source_id=uuid.uuid4(), quote="q")])

    assert EvidenceScore.over([finding]).total == 0

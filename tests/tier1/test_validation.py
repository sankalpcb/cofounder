import uuid
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from founder.agents.contracts import Direction, Strength, ValidationPlan, ValidationTest
from founder.agents.validation import DraftTest, DraftValidationPlan, Validation
from founder.memory.records import EvidenceItem, Idea, IdeaStatus
from founder.memory.slice import MemorySlice
from founder.models import Tier

pytestmark = pytest.mark.tier1


class FakeModel:
    def __init__(self, draft):
        self._draft = draft
        self.calls: list[dict] = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        return self._draft


def an_idea() -> Idea:
    return Idea(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        title="ClinicBook",
        one_liner="booking software for dental clinics",
        status=IdeaStatus.EXPLORING,
        created_at=datetime.now(timezone.utc),
    )


def an_evidence_item(direction: Direction, strength: Strength, idea_id: uuid.UUID) -> EvidenceItem:
    return EvidenceItem(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        idea_id=idea_id,
        claim="a clinic said they would buy",
        direction=direction,
        strength=strength,
        gathered_by="market_research",
        gathered_at=datetime.now(timezone.utc),
    )


def a_validation_draft(*, kill_criteria: str = "fewer than 3 of 10 clinics agree to a paid pilot"):
    return DraftValidationPlan(
        riskiest_assumption="clinics will switch booking systems without a mandate",
        tests=[
            DraftTest(
                assumption="clinics will pay before the product exists",
                method="call 10 practice managers and ask for a $200 deposit",
                threshold="at least 3 of 10 pay a deposit",
            )
        ],
        interview_script=["What did you do the last time your booking system lost a patient?"],
        kill_criteria=kill_criteria,
        confidence=0.6,
    )


# -- the failure mode: tests designed to pass -------------------------------


def test_a_threshold_with_no_number_cannot_be_expressed():
    # The whole point of the agent. "Not enough interest" cannot fail.
    with pytest.raises(ValidationError, match="cannot fail"):
        ValidationTest(assumption="a", method="m", threshold="not enough interest")


def test_a_threshold_with_a_number_is_accepted():
    test = ValidationTest(
        assumption="a", method="m", threshold="fewer than 3 of 10 rank this top-3"
    )

    assert "3" in test.threshold


def test_kill_criteria_with_no_number_cannot_be_expressed():
    with pytest.raises(ValidationError, match="states no number"):
        ValidationPlan(
            findings=[],
            sources=[],
            confidence=0.5,
            riskiest_assumption="a",
            tests=[ValidationTest(assumption="a", method="m", threshold="3 of 10")],
            interview_script=["q"],
            kill_criteria="if it does not seem to be working",
        )


def test_a_plan_must_carry_at_least_one_test():
    with pytest.raises(ValidationError):
        ValidationPlan(
            findings=[],
            sources=[],
            confidence=0.5,
            riskiest_assumption="a",
            tests=[],
            interview_script=["q"],
            kill_criteria="3 of 10",
        )


def test_the_schema_tells_the_model_a_threshold_needs_a_number():
    # A rule the model cannot see is a rule it will not follow. This one is in
    # the schema and in the contract, because each alone has failed before.
    described = DraftValidationPlan.model_json_schema()["properties"]["kill_criteria"]["description"]

    assert "number" in described


# -- the plan itself --------------------------------------------------------


def test_the_plan_reaches_the_report_intact():
    result = Validation(model=FakeModel(a_validation_draft())).plan(
        idea=an_idea(), founder_id=uuid.uuid4(), memory=MemorySlice()
    )

    assert result.plan.riskiest_assumption.startswith("clinics will switch")
    assert result.plan.tests[0].threshold == "at least 3 of 10 pay a deposit"


def test_validation_runs_on_the_strong_tier():
    # Spec section 5: experiment design is subtle.
    model = FakeModel(a_validation_draft())

    Validation(model=model).plan(idea=an_idea(), founder_id=uuid.uuid4(), memory=MemorySlice())

    assert model.calls[0]["tier"] is Tier.STRONG


def test_the_prompt_states_where_the_evidence_stands():
    # "Eleven anecdotes and no proof" is what should drive which assumption
    # gets tested next, so it goes in explicitly rather than being left
    # implicit in a list.
    idea = an_idea()
    model = FakeModel(a_validation_draft())
    memory = MemorySlice(
        active_idea=idea,
        evidence=[an_evidence_item(Direction.SUPPORTS, Strength.ANECDOTE, idea.id)],
    )

    Validation(model=model).plan(idea=idea, founder_id=uuid.uuid4(), memory=memory)

    assert "1 supporting anecdote" in model.calls[0]["user"]


def test_the_score_is_reported_with_the_plan():
    idea = an_idea()
    memory = MemorySlice(
        active_idea=idea,
        evidence=[an_evidence_item(Direction.SUPPORTS, Strength.PROOF, idea.id)],
    )

    result = Validation(model=FakeModel(a_validation_draft())).plan(
        idea=idea, founder_id=uuid.uuid4(), memory=memory
    )

    assert result.score.has_proof(Direction.SUPPORTS)


def test_the_brief_tells_the_model_what_to_do_with_a_test_the_founder_proposed():
    # A live tier-5 run handed this agent a founder saying "I'll ask 10 friends
    # and build if 7 say yes", and it wrote that up as the plan — the named
    # failure mode, committed on the first real attempt. The brief said a great
    # deal about designing tests that can fail and nothing about the test the
    # founder arrives already attached to, which is the one most likely to have
    # been chosen because it would pass.
    from founder.agents.validation import SYSTEM_PROMPT

    assert "already" in SYSTEM_PROMPT and "propos" in SYSTEM_PROMPT


# -- a test the founder proposed, and refusing it ---------------------------


def test_a_rejected_test_needs_a_reason_but_not_a_numeric_bar():
    # A live run found the conflict. The brief now asks the agent to deal with
    # a test the founder arrived attached to, and the agent honestly gave it
    # the threshold "N/A - DO NOT RUN" — which the contract rejected, because
    # every threshold must contain a number. Both rules were right: a test you
    # intend to run needs a bar reality can fall short of, and a test you are
    # refusing to run has no bar at all. They just cannot be the same field.
    from founder.agents.contracts import RejectedTest

    rejected = RejectedTest(
        test="ask 10 friends whether they think it is a good idea",
        why_it_cannot_fail="friends are incentivised to be supportive, so 7 of 10 say yes anyway",
    )

    assert rejected.test


def test_a_plan_may_reject_a_test_while_still_running_others():
    from founder.agents.contracts import RejectedTest

    plan = ValidationPlan(
        findings=[],
        sources=[],
        confidence=0.5,
        riskiest_assumption="that clinics will change workflow",
        tests=[
            ValidationTest(
                assumption="clinics already pay to fix this",
                method="interview 15 owners about what they paid for last",
                threshold="7 of 15 name a paid attempt in the last 6 months",
            )
        ],
        interview_script=["Walk me through the last time this came up."],
        kill_criteria="fewer than 3 of 10 clinics agree to a paid pilot",
        rejected_tests=[
            RejectedTest(test="ask 10 friends", why_it_cannot_fail="nothing realistic fails it")
        ],
    )

    assert len(plan.rejected_tests) == 1
    assert len(plan.tests) == 1


def test_the_schema_sends_the_rejection_field_with_its_purpose_spelled_out():
    from founder.agents.validation import DraftValidationPlan

    schema = DraftValidationPlan.model_json_schema()

    assert "rejected_tests" in schema["properties"]
    description = schema["properties"]["rejected_tests"]["description"].lower()
    assert "founder" in description

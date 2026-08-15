import uuid
from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from founder.agents.execution import DraftAction, DraftExecutionPlan, DraftMvpScope, Execution
from founder.memory.records import Idea, IdeaStatus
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


def an_execution_draft(*, due_in_days: int = 7, excluded: list[str] | None = None):
    return DraftExecutionPlan(
        mvp_scope=DraftMvpScope(
            included=["online booking page"],
            excluded=excluded if excluded is not None else ["payments", "SMS reminders"],
        ),
        pricing_hypothesis="$99/month per practice, undercutting Dentrix by 75%",
        first_10_channel="the 12 practice managers from the payments rollout",
        next_actions=[
            DraftAction(
                action="Email the 12 practice managers from the payments rollout",
                owner="founder",
                due_in_days=due_in_days,
                done_when="12 emails sent and replies logged in a sheet",
            )
        ],
        confidence=0.6,
    )


# -- the failure mode: advice-shaped output ---------------------------------


def test_an_mvp_scope_with_no_exclusions_cannot_be_expressed():
    # A scope with no explicit exclusions is not a scope. Spec section 4.5.
    with pytest.raises(ValidationError):
        DraftMvpScope(included=["everything"], excluded=[])


def test_every_action_carries_an_owner_and_a_definition_of_done():
    result = Execution(model=FakeModel(an_execution_draft())).plan(
        idea=an_idea(), founder_id=uuid.uuid4(), memory=MemorySlice()
    )

    action = result.plan.next_actions[0]
    assert action.owner == "founder"
    assert action.done_when.startswith("12 emails sent")


def test_the_exclusions_survive_to_the_plan():
    result = Execution(model=FakeModel(an_execution_draft(excluded=["payments"]))).plan(
        idea=an_idea(), founder_id=uuid.uuid4(), memory=MemorySlice()
    )

    assert result.plan.mvp_scope.excluded == ["payments"]


# -- dates are computed here, not written by the model ----------------------


def test_a_relative_due_date_becomes_a_real_date():
    # A model asked for a date writes one from whatever year it thinks it is.
    # Asked for a number of days, it writes a number of days.
    result = Execution(model=FakeModel(an_execution_draft(due_in_days=14))).plan(
        idea=an_idea(),
        founder_id=uuid.uuid4(),
        memory=MemorySlice(),
        today=date(2026, 8, 16),
    )

    assert result.plan.next_actions[0].due == date(2026, 8, 30)


def test_the_schema_asks_for_days_rather_than_a_date():
    described = DraftAction.model_json_schema()["properties"]["due_in_days"]["description"]

    assert "14" in described


def test_execution_runs_on_the_mid_tier():
    # Spec section 5: well-trodden ground, strong priors.
    model = FakeModel(an_execution_draft())

    Execution(model=model).plan(idea=an_idea(), founder_id=uuid.uuid4(), memory=MemorySlice())

    assert model.calls[0]["tier"] is Tier.MID

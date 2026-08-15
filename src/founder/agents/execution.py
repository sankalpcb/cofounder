"""Execution — MVP scope, pricing, first ten customers, next actions.

Brief: spec section 4.5. The named failure mode is **advice-shaped output**:
"talk to customers", "build an MVP", "consider a freemium tier". All true, all
free, none of them a thing anybody does on a Tuesday.

Two type-level rules turn advice back into work:

- Every ``next_action`` carries an owner, a date and a definition of done.
  Drop any one and it reverts to a suggestion. The date is real — the model
  gives a number of days and this module converts it against a known
  "today", the same trick onboarding uses for fact expiry, because models
  write "in a few weeks" when asked for a date and "2024-01-01" when asked
  for one in a year they think they are in.
- ``mvp_scope.excluded`` is required. A scope with no exclusions is not a
  scope, it is a wish; the exclusions are the only part anyone argues with.

This agent runs on the mid tier (spec section 5): well-trodden ground with
strong priors, where the returns to a stronger model are small.
"""

import uuid
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from pydantic import BaseModel, Field

from founder.agents.contracts import ExecutionPlan, MvpScope, NextAction
from founder.agents.sourcing import Model
from founder.memory.records import Idea
from founder.memory.slice import MemorySlice
from founder.models import Capability, Tier

AGENT_NAME = "execution"

#: A model asked for a date writes one from whatever year it believes it is
#: in. A model asked for a number of days writes a number of days. Onboarding
#: learned this for fact expiry; the same shape works here.
_IN_DAYS = (
    "how many days from today this is due, as a whole number (write 14, not "
    "'in two weeks'). Nothing worth doing is more than 90 days out at this stage"
)


class DraftAction(BaseModel):
    action: str = Field(
        min_length=1,
        description=(
            "one concrete thing to do, starting with a verb. 'Email the 12 practice "
            "managers from the payments rollout' — not 'do customer discovery'"
        ),
    )
    owner: str = Field(
        min_length=1,
        description=(
            "who does it. Usually the founder; name someone else only if the founder "
            "has actually told you that person exists"
        ),
    )
    due_in_days: int = Field(ge=0, le=365, description=_IN_DAYS)
    done_when: str = Field(
        min_length=1,
        description=(
            "how you would know it is finished, observably. 'Twelve emails sent and "
            "replies logged' — not 'discovery complete'"
        ),
    )


class DraftMvpScope(BaseModel):
    included: list[str] = Field(
        min_length=1, description="what the first version does. Keep it embarrassingly small"
    )
    excluded: list[str] = Field(
        min_length=1,
        description=(
            "what it deliberately does not do, including things that sound essential. "
            "Required: a scope with no exclusions is not a scope. This is the part "
            "the founder will argue with, which is why it has to be written down"
        ),
    )


class DraftExecutionPlan(BaseModel):
    """What the model is asked for. See spec section 4.5."""

    mvp_scope: DraftMvpScope
    pricing_hypothesis: str = Field(
        min_length=1,
        description=(
            "a number and a unit — what to charge, per what, to whom — plus why that "
            "number. A pricing 'strategy' with no number in it is not a hypothesis"
        ),
    )
    first_10_channel: str = Field(
        min_length=1,
        description=(
            "where the first ten paying customers come from, specifically. If the "
            "founder has relevant access, use it; 'content marketing' is not an answer"
        ),
    )
    next_actions: list[DraftAction] = Field(
        min_length=1, description="what to do next, in order, soonest first"
    )
    confidence: float = Field(ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class ExecutionResult:
    plan: ExecutionPlan


SYSTEM_PROMPT = """You turn an idea into work that can start this week.

Rules:
- Every action has an owner, a due date and a definition of done that someone \
else could check. If it cannot be checked, it is advice, and advice is free \
everywhere.
- The MVP scope must say what is deliberately left out. That list is the \
useful half.
- Pricing is a number. "Value-based pricing" is not a hypothesis.
- The first-ten channel uses what this founder actually has — the people they \
already reach, the places they are already credible. A channel any founder \
could use is a channel with no advantage in it.
- Fewer actions that are genuinely next beat a backlog."""


class Execution:
    """Turn an idea into dated work. Spec section 4.5."""

    def __init__(self, *, model: Model) -> None:
        self._model = model

    def plan(
        self,
        *,
        idea: Idea,
        founder_id: uuid.UUID,
        memory: MemorySlice,
        today: date | None = None,
    ) -> ExecutionResult:
        draft = self._model.structured(
            # Mid tier per spec section 5: well-trodden ground, strong priors.
            tier=Tier.MID,
            schema=DraftExecutionPlan,
            system=SYSTEM_PROMPT,
            user=_prompt(idea, memory),
            requires={Capability.STRUCTURED_OUTPUT},
        )

        start = today or datetime.now(timezone.utc).date()
        return ExecutionResult(
            plan=ExecutionPlan(
                findings=[],
                sources=[],
                confidence=draft.confidence,
                open_questions=draft.open_questions,
                mvp_scope=MvpScope(
                    included=draft.mvp_scope.included, excluded=draft.mvp_scope.excluded
                ),
                pricing_hypothesis=draft.pricing_hypothesis,
                first_10_channel=draft.first_10_channel,
                next_actions=[
                    NextAction(
                        action=action.action,
                        owner=action.owner,
                        due=start + timedelta(days=action.due_in_days),
                        done_when=action.done_when,
                    )
                    for action in draft.next_actions
                ],
            )
        )


def _prompt(idea: Idea, memory: MemorySlice) -> str:
    from founder.agents.sourcing import context_block

    return f"{context_block(memory)}Idea: {idea.title} — {idea.one_liner}"

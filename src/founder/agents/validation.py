"""Validation — turn an idea into tests that can fail.

Brief: spec section 4.4. The named failure mode is **tests designed to pass**,
which is the easiest self-deception in startups: run an experiment whose only
possible outcome is encouragement, and call the result validation.

What fights it is that a threshold with no number in it is rejected by the
type. "Not enough interest" cannot fail. "Fewer than 3 of 10 interviewees rank
this a top-3 problem" can, and is therefore worth running. The rule lives in
two places on purpose — in the schema the model is sent, because a rule it
cannot see is a rule it will not follow, and in the contract, because the
system has to hold the line even when a model ignores it.

The other half is *when* the bar is set. ``kill_criteria`` is written before
the test runs and stored in ``decisions`` at plan time, so it is chosen by a
founder not yet invested in the outcome. That write is the caller's job — see
``orchestrator/session.py`` — because deciding what is worth remembering
belongs to the orchestrator, not to a stateless specialist.

This agent searches lightly: its raw material is the idea and the evidence
already gathered, not the web. A validation plan is not a claim about the
world, so it needs no citations to be honest.
"""

import uuid
from dataclasses import dataclass

from pydantic import BaseModel, Field

from founder.agents.contracts import ValidationPlan, ValidationTest
from founder.agents.evidence import EvidenceScore
from founder.agents.sourcing import Model
from founder.memory.records import Idea
from founder.memory.slice import MemorySlice
from founder.models import Capability, Tier

AGENT_NAME = "validation"

#: Said to the model in the schema, and enforced by the contract. Both, because
#: either alone has failed before: a validator the model never saw produced
#: blank fields, and a description with no enforcement produced prose.
_FALSIFIABLE = (
    "must contain a specific number — a count, a percentage, a sum of money, a "
    "number of days. 'Not enough interest' is not a threshold because nothing "
    "could ever fail it; 'fewer than 3 of 10 interviewees rank this a top-3 "
    "problem' is one because it can happen"
)


class DraftTest(BaseModel):
    assumption: str = Field(
        min_length=1, description="the single belief this test is trying to break"
    )
    method: str = Field(
        min_length=1,
        description=(
            "what to actually do, concretely enough to start this week. Who is "
            "contacted, what they are shown, what is measured"
        ),
    )
    threshold: str = Field(min_length=1, description=f"the pass bar. It {_FALSIFIABLE}")


class DraftValidationPlan(BaseModel):
    """What the model is asked for. See spec section 4.4."""

    riskiest_assumption: str = Field(
        min_length=1,
        description=(
            "the one belief that, if wrong, makes everything else irrelevant. Not the "
            "easiest to test — the most load-bearing"
        ),
    )
    tests: list[DraftTest] = Field(
        min_length=1, description="tests that could actually come out badly, riskiest first"
    )
    interview_script: list[str] = Field(
        min_length=1,
        description=(
            "questions to ask a potential customer, about what they have already done "
            "rather than what they would do. Never pitch the idea in the question"
        ),
    )
    kill_criteria: str = Field(
        min_length=1,
        description=(
            f"what result would mean this idea is dead. It {_FALSIFIABLE}. Written now, "
            "before the tests run, so it is set by someone not yet invested in the answer"
        ),
    )
    confidence: float = Field(ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class ValidationResult:
    plan: ValidationPlan
    #: Where the idea stands before any of these tests run, so the founder can
    #: see whether the plan is testing the thing that is actually unproven.
    score: EvidenceScore


SYSTEM_PROMPT = """You design experiments that can fail. A test whose only \
possible outcome is encouragement is worse than no test, because it converts \
enthusiasm into false confidence.

Rules:
- Name the riskiest assumption first: the belief that, if wrong, makes the \
rest irrelevant. It is usually not the one that is easiest to test.
- Every test states a numeric pass bar, decided now, before it runs.
- Interview questions ask about what someone has already done — what they \
tried, what they paid, what they gave up on. Questions about what someone \
would do produce polite fiction.
- Never pitch the idea inside an interview question.
- kill_criteria states the result that means stop. Write the number you would \
accept today, not one you could argue your way past later.
- Look at the evidence already gathered. If the riskiest assumption has \
already been tested, say so and test the next one rather than repeating it."""


class Validation:
    """Design tests that can fail, and score what is already known. Spec section 4.4."""

    def __init__(self, *, model: Model) -> None:
        self._model = model

    def plan(
        self,
        *,
        idea: Idea,
        founder_id: uuid.UUID,
        memory: MemorySlice,
    ) -> ValidationResult:
        draft = self._model.structured(
            tier=Tier.STRONG,
            schema=DraftValidationPlan,
            system=SYSTEM_PROMPT,
            user=_prompt(idea, memory),
            requires={Capability.STRUCTURED_OUTPUT},
        )

        return ValidationResult(
            plan=ValidationPlan(
                findings=[],
                sources=[],
                confidence=draft.confidence,
                open_questions=draft.open_questions,
                riskiest_assumption=draft.riskiest_assumption,
                tests=[
                    ValidationTest(
                        assumption=test.assumption, method=test.method, threshold=test.threshold
                    )
                    for test in draft.tests
                ],
                interview_script=draft.interview_script,
                kill_criteria=draft.kill_criteria,
            ),
            score=EvidenceScore.over(memory.evidence),
        )


def _prompt(idea: Idea, memory: MemorySlice) -> str:
    """The idea, what is known about the founder, and where the evidence stands.

    The scorecard goes in explicitly rather than being left implicit in the
    evidence list, because "eleven anecdotes and no proof" is the observation
    that should drive which assumption gets tested next.
    """
    from founder.agents.sourcing import context_block

    score = EvidenceScore.over(memory.evidence)
    return (
        f"{context_block(memory)}"
        f"Idea: {idea.title} — {idea.one_liner}\n\n"
        f"Where the evidence stands: {score.describe()}"
    )

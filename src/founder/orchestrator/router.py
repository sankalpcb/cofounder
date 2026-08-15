"""Deciding which specialists a request needs, and combining what they say.

This is the part of the supervisor that makes the system agentic rather than a
pipeline (spec section 2). A fixed sequence cannot answer "I'm stuck on
pricing, help me think", which is most of what founders actually ask. So the
request is read, specialists are chosen, and their reports are synthesised.

Two things are deliberately constrained:

**Routing is a choice among named specialists, not free-form delegation.** The
model returns enum members. It cannot invent an eighth specialist, and it
cannot route to one that does not exist, because the schema does not let it
spell one.

**Synthesis cites the findings it uses, by index.** The same substitution
every sourced agent uses, applied one level up. Without it, synthesis is the
one place in the system where a claim could enter unsourced — the specialists
each verify their own quotes, and then a summariser could cheerfully assert
something none of them said. The indices resolve against the findings actually
collected, so a fabricated one is not expressible.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum

from pydantic import BaseModel, Field

from founder.agents.contracts import Finding, SpecialistReport
from founder.agents.sourcing import Model, context_block
from founder.memory.slice import MemorySlice
from founder.models import Capability, Tier


class RoutingError(Exception):
    """Raised when a route or a synthesis cannot be honoured."""


class Specialist(str, Enum):
    """The specialists a request can be routed to.

    An enum rather than a string, so adding the eighth (Signal Scout, M4) is a
    member here and a branch at the call site — and so the model cannot route
    to one that was never built.
    """

    IDEATION = "ideation"
    MARKET_RESEARCH = "market_research"
    COMPETITOR = "competitor"
    VALIDATION = "validation"
    EXECUTION = "execution"
    CRITIC = "critic"


#: What each specialist is for, in the words the router is given. The lesson
#: that produced ``FACT_KIND_GLOSSARY`` and ``STRENGTH_RUBRIC`` applies here
#: too: six bare names are not a menu, and a router guessing at what
#: "validation" means will send pricing questions to it.
_SPECIALIST_GLOSSARY = (
    "ideation: propose new ideas grounded in this founder's edge. Use when they "
    "have no idea yet, or want alternatives. "
    "market_research: size a market and find out what is true about it, with "
    "citations. Use for questions about how big, who buys, why now. "
    "competitor: who already exists, what they charge, who died trying. Use for "
    "questions about crowding, pricing comparables, or differentiation. "
    "validation: design tests that can fail, and set kill criteria. Use when the "
    "question is whether this is real rather than what it is. "
    "execution: MVP scope, pricing, first ten customers, dated next actions. Use "
    "when the idea is settled and the question is what to do on Monday. "
    "critic: argue the idea is bad. Use when the founder is committing to "
    "something, or has asked whether they are wrong."
)


class Route(BaseModel):
    """Which specialists to run, and what to tell them."""

    specialists: list[Specialist] = Field(
        min_length=1,
        description=(
            f"which specialists this request needs, in the order to run them. "
            f"Usually one; two when the question genuinely spans them. {_SPECIALIST_GLOSSARY}"
        ),
    )
    brief: str = Field(
        min_length=1,
        description=(
            "the task to hand the specialists, restated as a research question "
            "rather than as the founder's phrasing. This is what gets searched"
        ),
    )
    rationale: str = Field(
        min_length=1, description="why these and not others, in one sentence"
    )


ROUTER_PROMPT = """You route a founder's request to the specialists on their \
team. You do not answer the request yourself.

Rules:
- Choose the fewest specialists that can actually answer this. Routing to all \
of them is not thoroughness, it is a refusal to decide, and it costs the \
founder six times as much.
- The brief you write is what gets searched, so make it a question about the \
world rather than a restatement of how the founder feels.
- What you know about the founder shapes the brief. It does not choose the \
specialist — a question about pricing is a pricing question whoever asks it."""


class Router:
    """Choose the specialists a request needs. Spec section 2."""

    def __init__(self, *, model: Model) -> None:
        self._model = model

    def route(self, *, request: str, memory: MemorySlice | None = None) -> Route:
        return self._model.structured(
            tier=Tier.STRONG,
            schema=Route,
            system=ROUTER_PROMPT,
            user=f"{context_block(memory)}The founder asked:\n{request}",
            requires={Capability.STRUCTURED_OUTPUT},
        )


# --------------------------------------------------------------------------
# Synthesis
# --------------------------------------------------------------------------


class DraftSynthesis(BaseModel):
    answer: str = Field(
        min_length=1,
        description=(
            "the answer to what the founder actually asked, in plain prose. Reference "
            "the numbered findings you are relying on as [1], [2] inline"
        ),
    )
    used_findings: list[int] = Field(
        description=(
            "the numbers of the findings your answer rests on. Every substantive "
            "claim you make should be traceable to one of these"
        )
    )
    disagreements: list[str] = Field(
        default_factory=list,
        description=(
            "where the specialists contradicted each other. Do not resolve these "
            "silently — a conflict between the research and the critic is the most "
            "useful thing on the page"
        ),
    )
    next_step: str = Field(
        min_length=1, description="the single most useful thing to do next, concretely"
    )
    confidence: float = Field(ge=0.0, le=1.0)


@dataclass(frozen=True)
class Synthesis:
    """One answer, and the findings it actually rests on."""

    answer: str
    next_step: str
    grounded_in: list[Finding] = field(default_factory=list)
    disagreements: list[str] = field(default_factory=list)
    confidence: float = 0.0

    @property
    def is_grounded(self) -> bool:
        """False when the answer rests on nothing any specialist reported.

        Not fatal — some questions are answered by the shape of what was found
        rather than by a particular claim — but worth showing, because an
        ungrounded synthesis is where a system that cites everything can still
        end up asserting something new.
        """
        return bool(self.grounded_in)


SYNTHESIS_PROMPT = """You are combining what a founder's specialists reported \
into one answer for them.

Rules:
- Answer what was actually asked. A summary of each report is not an answer.
- Every substantive claim traces to a numbered finding. If the reports do not \
support something, do not say it — say what is still unknown instead.
- Where two specialists disagree, say so plainly and say which you find more \
credible and why. Do not average them into a bland middle.
- Be short. The reports are already there for anyone who wants the detail."""


class Synthesizer:
    """Combine specialist reports into one grounded answer."""

    def __init__(self, *, model: Model) -> None:
        self._model = model

    def synthesize(
        self,
        *,
        request: str,
        reports: Sequence[SpecialistReport],
        memory: MemorySlice | None = None,
    ) -> Synthesis:
        findings = [finding for report in reports for finding in report.findings]

        draft = self._model.structured(
            tier=Tier.STRONG,
            schema=DraftSynthesis,
            system=SYNTHESIS_PROMPT,
            user=_synthesis_prompt(request, findings, memory),
            requires={Capability.STRUCTURED_OUTPUT, Capability.LONG_CONTEXT},
        )

        return Synthesis(
            answer=draft.answer,
            next_step=draft.next_step,
            grounded_in=[_finding(index, findings) for index in dict.fromkeys(draft.used_findings)],
            disagreements=draft.disagreements,
            confidence=draft.confidence,
        )


def _finding(index: int, findings: Sequence[Finding]) -> Finding:
    """Resolve a 1-based finding number against what was actually collected."""
    if not 1 <= index <= len(findings):
        raise RoutingError(
            f"synthesis cites finding {index} but only {len(findings)} were collected"
        )
    return findings[index - 1]


def _synthesis_prompt(
    request: str, findings: Sequence[Finding], memory: MemorySlice | None
) -> str:
    """Number every finding across every report, so one index space spans them all."""
    if not findings:
        numbered = "(the specialists returned no verified findings)"
    else:
        numbered = "\n".join(
            f"[{index}] ({finding.direction.value if finding.direction else 'unclassified'}"
            f"/{finding.strength.value if finding.strength else 'unrated'}) {finding.claim}"
            for index, finding in enumerate(findings, start=1)
        )

    return (
        f"{context_block(memory)}The founder asked:\n{request}\n\n"
        f"What the specialists found:\n{numbered}"
    )

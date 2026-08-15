"""Market Research — the first specialist, and the shape the rest follow.

Brief, tools, output schema, and one named failure mode the design fights
directly. Here that failure mode is the confident unsourced number.

Two of the three mechanisms that fight it are now shared with every other
sourced specialist and live in ``sourcing.py``: citation by index rather than
by id, and quote verification against cached page text. The third is specific
to this agent — the arithmetic behind a market size is recomputed here rather
than trusted, because a plausible-looking multiplication is exactly what a
model gets subtly wrong.
"""

import ast
import operator
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from founder.agents.contracts import (
    Derivation,
    DerivationInput,
    Finding,
    MarketSize,
    MarketSizeShape,
    ResearchDossier,
    Source,
)
from founder.agents.groundedness import quote_is_supported
from founder.agents.sourcing import (
    ABSOLUTE_UNITS,
    DraftCitation,
    DraftFinding,
    Mining,
    Model,
    Search,
    SourcingError,
    context_block,
    gather,
    mine,
    number_sources,
    resolve,
    verify,
)
from founder.memory.slice import MemorySlice
from founder.memory.store import MemoryStore
from founder.models import Capability, Tier

#: This agent's failures are sourcing failures, so they are the same exception.
#: An alias rather than a subclass: callers already catch ``ResearchError``,
#: and a subclass would mean a citation raised from shared code no longer
#: matched the name the CLI handles.
ResearchError = SourcingError

__all__ = [
    "DraftCitation",
    "DraftDerivation",
    "DraftDerivationInput",
    "DraftDossier",
    "DraftFinding",
    "DraftMarketSize",
    "MarketResearch",
    "ResearchError",
    "ResearchResult",
    "evaluate",
]


class DraftDerivationInput(BaseModel):
    name: str = Field(min_length=1)
    value: float = Field(description=f"the input's value in {ABSOLUTE_UNITS}")
    citation: DraftCitation


class DraftDerivation(BaseModel):
    inputs: list[DraftDerivationInput] = Field(min_length=1)
    formula: str = Field(
        min_length=1,
        description=(
            "arithmetic over the input names and nothing else — names, numbers, "
            "+ - * / and brackets, as in 'clinics * annual_spend'. Not a sentence, "
            "not an explanation, not a note about what could not be worked out. "
            "It is evaluated as arithmetic, so prose here fails the run"
        ),
    )
    result: float


class DraftMarketSize(MarketSizeShape):
    """Market size as the model is asked to express it.

    ``uncertainty`` is required here even though the final contract demands it
    only for a range. Leaving it optional was tried against a real model and
    failed: the JSON schema sent to the provider showed the field as optional,
    so the provider had no reason to fill it and the run died on the schema
    retry. A rule the model cannot see is a rule it will not follow, so the
    requirement moved into the schema where structured output enforces it. For
    a derivation the field still earns its place, recording what the
    calculation assumes.
    """

    derivation: DraftDerivation | None = Field(
        default=None,
        description=(
            "a calculation whose every input is a figure quoted from one of the "
            "sources. Use it when the sources publish the figures you need. Leave "
            "it null and fill low and high instead whenever they do not — that is "
            "the expected answer for a market nobody has measured, not a lesser "
            "one. Never put an explanation of why a derivation was impossible in "
            "here; say that in uncertainty"
        ),
    )
    low: float | None = Field(
        default=None, description=f"lower bound when no derivation is possible, in {ABSOLUTE_UNITS}"
    )
    high: float | None = Field(
        default=None, description=f"upper bound when no derivation is possible, in {ABSOLUTE_UNITS}"
    )
    uncertainty: str = Field(
        min_length=1,
        description="what makes this figure uncertain, or what a derivation assumes",
    )


class DraftDossier(BaseModel):
    """What the model is asked for. See spec section 4.2."""

    findings: list[DraftFinding]
    market_size: DraftMarketSize
    incumbents: list[str]
    why_now: str = Field(min_length=1)
    risks: list[str]
    confidence: float = Field(ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class ResearchResult:
    """The dossier, plus what was thrown away getting to it.

    Discards are returned rather than logged away: how much a run had to drop
    is the most direct read on whether its sources were any good.
    """

    dossier: ResearchDossier
    discarded: list[Finding] = field(default_factory=list)
    #: Claims that cited a source number no page in this run answers to.
    fabricated: list[str] = field(default_factory=list)
    #: What the cheap pass read and what it kept. Reported for the same reason
    #: discards are: a split nobody measures is a split nobody knows is working.
    mining: Mining = field(default_factory=Mining)


SYSTEM_PROMPT = """You are a market research analyst. You are given numbered \
sources and must report only what those sources support.

Rules:
- Every claim cites at least one source by its number, with a quote copied \
verbatim from that source. Quotes are checked against the source text; an \
invented quote discards the claim.
- Never state a market size you cannot support. Either derive it from sourced \
inputs, or give a low/high range with a stated reason for the uncertainty. A \
bare point estimate is a failure.
- If the sources publish no figures to derive from, leave the derivation out \
entirely and give a range. That is the right answer for a market nobody has \
measured, not a second-best one, and the range's low and high must differ.
- A derivation's formula is plain arithmetic over its own input names, and is \
recomputed independently, so the inputs must be right rather than the result.
- If the sources do not cover something, say so in open_questions rather than \
filling the gap from memory.
- What you are told about the founder is context for which risks and \
incumbents matter to them. It is never evidence: it cannot support a claim, \
and a claim it appears to support still needs a source."""


class MarketResearch:
    """Produce a cited dossier on a topic. Spec section 4.2."""

    def __init__(self, *, search: Search, model: Model, store: MemoryStore) -> None:
        self._search = search
        self._model = model
        self._store = store

    def research(
        self,
        *,
        topic: str,
        founder_id: uuid.UUID,
        max_results: int = 8,
        memory: MemorySlice | None = None,
    ) -> ResearchResult:
        """Research ``topic``, in the light of what is known about this founder.

        The slice is context, never evidence. What the founder has told us
        changes which risks are worth naming and which incumbents matter; it
        can never support a claim, because a claim is supported by a source.
        """
        sources, bodies = gather(
            search=self._search,
            store=self._store,
            query=topic,
            founder_id=founder_id,
            max_results=max_results,
        )
        # The cheap tier reads; the strong tier interprets what it kept. Spec
        # section 5. The prompt is built from the mined reading, but every
        # quote is checked against ``bodies`` — the page as fetched — so the
        # split can lose text and can never manufacture it.
        mining = mine(model=self._model, query=topic, sources=sources, bodies=bodies)
        draft = self._model.structured(
            tier=Tier.STRONG,
            schema=DraftDossier,
            system=SYSTEM_PROMPT,
            user=_prompt(topic, sources, mining.reading, memory),
            requires={Capability.TOOL_USE, Capability.STRUCTURED_OUTPUT, Capability.LONG_CONTEXT},
        )
        return self._assemble(draft, sources, bodies, mining)

    def _assemble(
        self,
        draft: DraftDossier,
        sources: list[Source],
        bodies: dict[uuid.UUID, str],
        mining: Mining,
    ) -> ResearchResult:
        verified = verify(draft.findings, sources, bodies)

        dossier = ResearchDossier(
            findings=verified.kept,
            sources=sources,
            confidence=draft.confidence,
            open_questions=draft.open_questions,
            market_size=_market_size(draft.market_size, sources, bodies),
            incumbents=draft.incumbents,
            why_now=draft.why_now,
            risks=draft.risks,
        )
        return ResearchResult(
            dossier=dossier,
            discarded=verified.discarded,
            fabricated=verified.fabricated,
            mining=mining,
        )


def _market_size(
    draft: DraftMarketSize, sources: Sequence[Source], bodies: dict[uuid.UUID, str]
) -> MarketSize:
    """Resolve and verify a market size, recomputing any derivation.

    A derivation with an unsupported input fails the run instead of quietly
    degrading to a range: degrading would hide that a number was invented.
    """
    if draft.derivation is None:
        return MarketSize(low=draft.low, high=draft.high, uncertainty=draft.uncertainty)

    inputs = []
    for draft_input in draft.derivation.inputs:
        citation = resolve(draft_input.citation, sources)
        if not quote_is_supported(citation.quote, bodies.get(citation.source_id, "")):
            raise ResearchError(
                f"market size input {draft_input.name!r} is not supported by its source: "
                f"{citation.quote!r}"
            )
        inputs.append(DerivationInput(name=draft_input.name, value=draft_input.value, citation=citation))

    return MarketSize(
        # A sourced calculation still rests on assumptions, so the caveat
        # travels with the number rather than being dropped as redundant.
        uncertainty=draft.uncertainty,
        derivation=Derivation(
            inputs=inputs,
            formula=draft.derivation.formula,
            result=evaluate(draft.derivation.formula, {i.name: i.value for i in inputs}),
        ),
    )


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _identifier(name: str) -> str:
    """Normalise an input name so it can be referenced from a formula."""
    return re.sub(r"\W+", "_", name.strip()).lower()


def evaluate(formula: str, values: dict[str, float]) -> float:
    """Evaluate plain arithmetic over named inputs.

    The formula comes from a model, so it is treated as untrusted input:
    numbers, names and arithmetic operators only. Anything else raises rather
    than executing — this is a calculator, not an interpreter.
    """
    variables = {_identifier(name): value for name, value in values.items()}

    def visit(node: ast.AST) -> float:
        match node:
            case ast.Expression():
                return visit(node.body)
            case ast.Constant(value=value) if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
            case ast.Name(id=name) if name in variables:
                return float(variables[name])
            case ast.Name(id=name):
                raise ResearchError(f"formula {formula!r} refers to unknown input {name!r}")
            case ast.BinOp(op=op) if type(op) in _OPERATORS:
                return _OPERATORS[type(op)](visit(node.left), visit(node.right))
            case ast.UnaryOp(op=op) if type(op) in _OPERATORS:
                return _OPERATORS[type(op)](visit(node.operand))
            case _:
                raise ResearchError(f"formula {formula!r} is not plain arithmetic")

    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise ResearchError(f"formula {formula!r} could not be parsed") from exc

    try:
        return visit(tree)
    except ZeroDivisionError as exc:
        raise ResearchError(f"formula {formula!r} divides by zero") from exc


def _prompt(
    topic: str,
    sources: Sequence[Source],
    bodies: dict[uuid.UUID, str],
    memory: MemorySlice | None = None,
) -> str:
    """Memory first, sources last.

    The sources are long, and the last thing in a prompt is the thing a model
    treats as the material to work on.
    """
    return (
        f"{context_block(memory)}Research topic: {topic}\n\n"
        f"Sources:\n\n{number_sources(sources, bodies)}"
    )

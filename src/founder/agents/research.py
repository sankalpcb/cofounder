"""Market Research — the first specialist, and the shape the rest follow.

Brief, tools, output schema, and one named failure mode the design fights
directly. Here that failure mode is the confident unsourced number, and three
mechanisms fight it:

1. The model cites sources by **index**, never by id. Indices are resolved
   against pages this run actually fetched, so a fabricated citation is not a
   thing the model can express — it has no way to spell an id that did not
   come from a real page.
2. Every quote is checked against the cached page text before the claim is
   allowed into the dossier.
3. The arithmetic behind a market size is recomputed here rather than trusted,
   because a plausible-looking multiplication is exactly what a model gets
   subtly wrong.
"""

import ast
import operator
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel, Field

from founder.agents.contracts import (
    Citation,
    Derivation,
    DerivationInput,
    Direction,
    Finding,
    MarketSize,
    MarketSizeShape,
    ResearchDossier,
    Source,
    Strength,
)
from founder.agents.groundedness import quote_is_supported
from founder.memory.slice import MemorySlice
from founder.memory.store import MemoryStore
from founder.models import Capability, Tier
from founder.tools.search import SearchResult


class ResearchError(Exception):
    """Raised when a run cannot produce an honestly sourced dossier."""


# --------------------------------------------------------------------------
# Model-facing draft types.
#
# These mirror the report contracts with one difference: citations are integer
# indices into the numbered sources in the prompt. That single substitution is
# what makes a fabricated source id impossible rather than merely detectable.
# --------------------------------------------------------------------------


class DraftCitation(BaseModel):
    source: int = Field(ge=1, description="1-based index of the numbered source")
    quote: str = Field(min_length=1, description="text copied verbatim from that source")


class DraftFinding(BaseModel):
    claim: str = Field(min_length=1)
    citations: list[DraftCitation] = Field(min_length=1)
    direction: Direction = Field(
        description=(
            "whether this claim is good news for the idea being researched, bad news, "
            "or neither. Neutral is a real answer; most market facts are neutral"
        )
    )
    strength: Strength = Field(
        description=(
            "anecdote for one person's experience, signal for aggregated or indirect "
            "measurement, proof for a direct measurement of the thing itself"
        )
    )


#: Sources quote money as "1.82B" or "$4.5 million". A model copying that
#: shorthand into a float silently changes the figure by orders of magnitude,
#: so every numeric field says which form it wants.
_ABSOLUTE_UNITS = (
    "absolute units, never abbreviated: write 1820000000 for 1.82 billion, "
    "not 1.82"
)


class DraftDerivationInput(BaseModel):
    name: str = Field(min_length=1)
    value: float = Field(description=f"the input's value in {_ABSOLUTE_UNITS}")
    citation: DraftCitation


class DraftDerivation(BaseModel):
    inputs: list[DraftDerivationInput] = Field(min_length=1)
    formula: str = Field(min_length=1, description="arithmetic over the input names")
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
        default=None, description="preferred: a calculation whose every input is sourced"
    )
    low: float | None = Field(
        default=None, description=f"lower bound when no derivation is possible, in {_ABSOLUTE_UNITS}"
    )
    high: float | None = Field(
        default=None, description=f"upper bound when no derivation is possible, in {_ABSOLUTE_UNITS}"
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


class Search(Protocol):
    def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]: ...


class Model(Protocol):
    def structured(self, **kwargs): ...


SYSTEM_PROMPT = """You are a market research analyst. You are given numbered \
sources and must report only what those sources support.

Rules:
- Every claim cites at least one source by its number, with a quote copied \
verbatim from that source. Quotes are checked against the source text; an \
invented quote discards the claim.
- Never state a market size you cannot support. Either derive it from sourced \
inputs, or give a low/high range with a stated reason for the uncertainty. A \
bare point estimate is a failure.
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
        sources, bodies = self._gather(topic, founder_id, max_results)
        draft = self._model.structured(
            tier=Tier.STRONG,
            schema=DraftDossier,
            system=SYSTEM_PROMPT,
            user=_prompt(topic, sources, bodies, memory),
            requires={Capability.TOOL_USE, Capability.STRUCTURED_OUTPUT, Capability.LONG_CONTEXT},
        )
        return self._assemble(draft, sources, bodies)

    def _gather(
        self, topic: str, founder_id: uuid.UUID, max_results: int
    ) -> tuple[list[Source], dict[uuid.UUID, str]]:
        """Search, then cache every result so its text can back a citation later."""
        results = self._search.search(topic, max_results=max_results)
        if not results:
            # Prompting with no sources invites the model to answer from
            # memory, which is precisely the output this agent exists to avoid.
            raise ResearchError(f"search returned no sources for {topic!r}")

        sources: list[Source] = []
        bodies: dict[uuid.UUID, str] = {}
        for result in results:
            source = self._store.save_source(
                founder_id=founder_id, url=result.url, title=result.title, body=result.body
            )
            sources.append(source)
            bodies[source.id] = result.body
        return sources, bodies

    def _assemble(
        self, draft: DraftDossier, sources: list[Source], bodies: dict[uuid.UUID, str]
    ) -> ResearchResult:
        kept: list[Finding] = []
        discarded: list[Finding] = []

        for draft_finding in draft.findings:
            citations = [_resolve(citation, sources) for citation in draft_finding.citations]
            supported = [c for c in citations if quote_is_supported(c.quote, bodies.get(c.source_id, ""))]
            finding = Finding(
                claim=draft_finding.claim,
                citations=supported or citations,
                direction=draft_finding.direction,
                strength=draft_finding.strength,
            )
            if supported:
                kept.append(finding)
            else:
                # Recorded rather than dropped silently: a run that invents
                # half its claims should be visible as such.
                discarded.append(finding)

        dossier = ResearchDossier(
            findings=kept,
            sources=sources,
            confidence=draft.confidence,
            open_questions=draft.open_questions,
            market_size=_market_size(draft.market_size, sources, bodies),
            incumbents=draft.incumbents,
            why_now=draft.why_now,
            risks=draft.risks,
        )
        return ResearchResult(dossier=dossier, discarded=discarded)


def _resolve(citation: DraftCitation, sources: Sequence[Source]) -> Citation:
    """Turn a 1-based source index into the id of a page this run fetched."""
    if citation.source > len(sources):
        raise ResearchError(
            f"citation points at source {citation.source} but only {len(sources)} were provided"
        )
    return Citation(source_id=sources[citation.source - 1].id, quote=citation.quote)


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
        citation = _resolve(draft_input.citation, sources)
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
    """Number the sources so the model can cite them without inventing ids."""
    numbered = "\n\n".join(
        f"[{index}] {source.url}\n{bodies.get(source.id, '')}"
        for index, source in enumerate(sources, start=1)
    )
    # Memory goes first and sources last: the sources are long, and the last
    # thing in a prompt is the thing a model treats as the material to work on.
    context = f"{memory.render()}\n\n" if memory is not None and not memory.is_empty else ""
    return f"{context}Research topic: {topic}\n\nSources:\n\n{numbered}"

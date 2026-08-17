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

from pydantic import BaseModel, Field, field_validator

from founder.agents.contracts import (
    Assumption,
    Derivation,
    DerivationInput,
    Finding,
    GrowthRate,
    MarketNarrowing,
    MarketSize,
    MarketSizeShape,
    ResearchDossier,
    Som,
    Source,
)
from founder.agents.groundedness import quote_is_supported
from founder.agents.sourcing import (
    ABSOLUTE_UNITS,
    DraftCitation,
    DraftFinding,
    Mining,
    Model,
    Query,
    Search,
    SourcingError,
    context_block,
    gather_many,
    mine,
    number_sources,
    resolve,
    verify,
)
from founder.memory.records import FactKind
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
    "check_arithmetic",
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

    @field_validator("formula")
    @classmethod
    def _must_be_arithmetic(cls, formula: str) -> str:
        """Refuse a formula that is not arithmetic, here rather than later.

        A live run put "No derivation - sources publish no aggregate market
        size..." in this field: the right judgement, written into the one field
        that is computed rather than read. The description already forbids it
        and said so twice; a rule stated more loudly is still only a rule.

        Raised here it is a schema violation, which ``ModelClient.structured``
        quotes back to the model for one retry — and a model told which field
        it broke usually moves the sentence to ``uncertainty`` and leaves the
        derivation out, which is the answer the prompt was asking for. Raised
        after assembly it was fatal, and a founder got a stack trace instead of
        a dossier.
        """
        try:
            check_arithmetic(formula)
        except ResearchError as exc:
            raise ValueError(
                f"{exc}. If the sources publish no figures to derive from, omit "
                f"the derivation entirely, give low and high instead, and say why "
                f"in uncertainty"
            ) from exc
        return formula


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


class DraftAssumption(BaseModel):
    """A claim with no source, as the model is asked to express it."""

    claim: str = Field(min_length=1)
    rests_on: str = Field(min_length=1, description="what this takes to be true")
    falsified_by: str = Field(
        min_length=1,
        description=(
            "what observation would prove it wrong. A specific, countable thing "
            "someone could go and check — not 'if the market changes'"
        ),
    )


class DraftGrowthRate(BaseModel):
    cagr: float = Field(description="a fraction: 0.14 for 14 percent, never 14")
    period: str = Field(min_length=1, description="the window, as in '2024-2030'")
    citation: DraftCitation


class DraftNarrowing(BaseModel):
    """SAM and SOM as the model is asked for them.

    The SOM is split into a value, a share and an assumption rather than
    offered as a figure with a citation slot. A citation slot is an invitation,
    and there is nothing on the web that says what share this founder will win.
    """

    sam: DraftMarketSize = Field(
        description="the market inside the founder's stated geography and segment"
    )
    som_value: float = Field(
        gt=0.0, description=f"obtainable in year one, in {ABSOLUTE_UNITS}"
    )
    som_share: float = Field(gt=0.0, le=1.0, description="that value as a fraction of the SAM")
    som_assumption: DraftAssumption = Field(
        description=(
            "why that share is reachable for this founder, and what would show it "
            "is not. No source can support this figure, so it is stated as an "
            "assumption rather than dressed as a finding"
        )
    )
    growth: DraftGrowthRate | None = None


class DraftDossier(BaseModel):
    """What the model is asked for. See spec section 4.2."""

    findings: list[DraftFinding]
    market_size: DraftMarketSize
    incumbents: list[str]
    why_now: str = Field(min_length=1)
    risks: list[str]
    narrowing: DraftNarrowing | None = Field(
        default=None,
        description=(
            "SAM, SOM and growth. Fill this only when you were told the founder's "
            "market. With no stated market, leave it null and say in open_questions "
            "that you would need one — a SAM taken from a global figure is the most "
            "misleading number this report can carry"
        ),
    )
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
- A SAM is the market inside the founder's stated geography and segment. If \
you were not told one, do not produce a narrowing at all; say in open_questions \
that you would need to know the market. A SAM taken from a global figure is \
worse than no SAM.
- A SOM is what this founder could obtain in year one. No source can support \
it, so it is stated as an assumption carrying what it rests on and what \
specific observation would prove it wrong. Do not attach a citation to it.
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
        market = market_of(memory)
        sources, bodies = gather_many(
            search=self._search,
            store=self._store,
            queries=market_queries(topic, market=market),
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
            user=_prompt(topic, sources, mining.reading, memory, market),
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
            narrowing=_narrowing(draft.narrowing, sources, bodies),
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


def market_queries(topic: str, *, market: str | None) -> list[Query]:
    """What to search, given a topic and the market it is bounded by.

    Three questions rather than one. The topic itself is what this agent always
    asked; a size query wants depth, because market reports are long and the
    figure is buried; a growth query wants recency, because a CAGR published in
    2019 for 2019-2024 is a historical fact wearing a forecast's clothes and is
    what an unbounded query returns first.

    With no market fact there is only the topic. A sizing query with no
    geography returns global figures, and a global figure narrowed by nothing
    is exactly the SAM this agent must refuse to invent.
    """
    if market is None:
        return [Query(topic)]
    return [
        Query(topic),
        Query(f"{topic} market size {market}", search_depth="advanced"),
        Query(f"{topic} market growth forecast CAGR {market}", time_range="year"),
    ]


def market_of(memory: MemorySlice | None) -> str | None:
    """The founder's stated market, if they stated one."""
    if memory is None:
        return None
    return next((fact.value for fact in memory.profile if fact.kind is FactKind.MARKET), None)


def _narrowing(
    draft: DraftNarrowing | None,
    sources: Sequence[Source],
    bodies: dict[uuid.UUID, str],
) -> MarketNarrowing | None:
    """Resolve a narrowing, verifying everything in it that has a source.

    The SAM goes through the same recompute-and-verify as the TAM. The SOM does
    not, because it has nothing to verify against — which is precisely why it
    is an ``Assumption`` and not a figure with a citation.
    """
    if draft is None:
        return None

    growth = None
    if draft.growth is not None:
        citation = resolve(draft.growth.citation, sources)
        if quote_is_supported(citation.quote, bodies.get(citation.source_id, "")):
            growth = GrowthRate(
                cagr=draft.growth.cagr, period=draft.growth.period, citation=citation
            )
        # Otherwise dropped rather than raised. A narrowing without a growth
        # rate is still a narrowing; a narrowing carrying an invented CAGR is a
        # claim about the future with a source number bolted to it.

    return MarketNarrowing(
        sam=_market_size(draft.sam, sources, bodies),
        som=Som(
            value=draft.som_value,
            share_of_sam=draft.som_share,
            assumption=Assumption(
                claim=draft.som_assumption.claim,
                rests_on=draft.som_assumption.rests_on,
                falsified_by=draft.som_assumption.falsified_by,
            ),
        ),
        growth=growth,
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


#: Everything a formula is allowed to be made of, beside the operators
#: themselves. ``Load`` is here because every name carries one.
_ARITHMETIC_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Name, ast.Constant, ast.Load)


def check_arithmetic(formula: str) -> ast.Expression:
    """Parse ``formula`` as plain arithmetic, or raise saying why.

    Shape only: whether the names resolve is a question about a particular set
    of inputs, and this is asked in places that do not have them. Lives apart
    from ``evaluate`` so that "plain arithmetic" has one definition, checked
    both when the model's reply is validated and again before anything is
    computed from it.
    """
    try:
        tree = ast.parse(formula, mode="eval")
    except SyntaxError as exc:
        raise ResearchError(
            f"formula {formula!r} is not arithmetic: it must be the input names, "
            f"numbers and + - * / ( ) and nothing else"
        ) from exc

    for node in ast.walk(tree):
        if isinstance(node, (ast.BinOp, ast.UnaryOp)):
            if type(node.op) not in _OPERATORS:
                raise ResearchError(f"formula {formula!r} uses an operator that is not arithmetic")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ResearchError(f"formula {formula!r} is not plain arithmetic")
        elif not isinstance(node, _ARITHMETIC_NODES) and type(node) not in _OPERATORS:
            raise ResearchError(f"formula {formula!r} is not plain arithmetic")

    return tree


def evaluate(formula: str, values: dict[str, float]) -> float:
    """Evaluate plain arithmetic over named inputs.

    The formula comes from a model, so it is treated as untrusted input:
    numbers, names and arithmetic operators only. Anything else raises rather
    than executing — this is a calculator, not an interpreter.

    The draft schema rejects a non-arithmetic formula before this is ever
    reached. The walk below stays anyway: the guarantee that nothing else is
    executed should not rest on which path built the derivation.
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
        return visit(check_arithmetic(formula))
    except ZeroDivisionError as exc:
        raise ResearchError(f"formula {formula!r} divides by zero") from exc


def _prompt(
    topic: str,
    sources: Sequence[Source],
    bodies: dict[uuid.UUID, str],
    memory: MemorySlice | None = None,
    market: str | None = None,
) -> str:
    """Memory first, sources last.

    The sources are long, and the last thing in a prompt is the thing a model
    treats as the material to work on.

    The market is stated in its own line rather than left to be found among the
    profile facts. Whether to narrow at all turns on it, and a rule that hangs
    on something the model has to go looking for is a rule it will follow
    sometimes.
    """
    stated = (
        f"The founder sells into: {market}\n\n"
        if market
        else "The founder has not stated a market. Do not narrow one.\n\n"
    )
    return (
        f"{context_block(memory)}{stated}Research topic: {topic}\n\n"
        f"Sources:\n\n{number_sources(sources, bodies)}"
    )

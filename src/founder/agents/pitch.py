"""Pitch — assemble the argument for one kept idea. Spec P7.

The named failure mode is **the fundable-looking deck**: a deck reads as
investment-grade exactly when every slide is full, which makes fullness the
property to distrust.

Two mechanisms fight it, and the first is structural. Pitch does no sourcing.
It never fetches a page, so it can never quote one, so it has nothing from
which to build a ``Citation`` — and a ``Finding`` requires at least one. Every
finding on every slide therefore arrived already-verified from an upstream
report, selected by index, and everything Pitch concludes itself is an
``Assumption`` because that is the only thing its output schema can express.
This is the same move as citation-by-index in ``sourcing.py``: the wrong
output is not detected, it is unspellable.

The second is that readiness is counted and printed rather than left to the
reader. See ``PitchDeck.readiness``.

Selecting findings by index rather than restating them is what keeps the first
mechanism true in practice. A schema with a free-text claim field would let the
model paraphrase a finding into something its citation no longer supports, and
the paraphrase would inherit a quote that had passed verification — a laundered
claim, which is worse than an unsourced one because it arrives pre-trusted.
"""

import uuid
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from founder.agents.contracts import (
    Assumption,
    CompetitorMap,
    ExecutionPlan,
    Finding,
    MarketNarrowing,
    PitchDeck,
    ResearchDossier,
    Slide,
    Source,
)
from founder.memory.records import Idea
from founder.memory.slice import MemorySlice
from founder.models import Capability, Tier

AGENT_NAME = "pitch"

#: The slides an investor deck argues through. Fixed rather than model-chosen:
#: a deck missing its competition slide is not a stylistic variation, and a
#: model asked to pick its own sections will quietly drop the one it has least
#: to say about — which is reliably the one the founder most needed to see.
SLIDE_NAMES = (
    "Problem",
    "Solution",
    "Market",
    "Competition",
    "Business model",
    "Why now",
    "Why us",
    "Traction",
    "Team",
    "Risks",
    "Ask",
)

#: Slides no source can ever speak to. Named so the agent is asked for
#: assumptions and gaps on them, rather than being disappointed by an absence
#: of findings it was never going to have.
FOUNDER_ONLY = frozenset({"Traction", "Team", "Ask"})


class DraftAssumption(BaseModel):
    claim: str = Field(min_length=1)
    rests_on: str = Field(min_length=1, description="what this takes to be true")
    falsified_by: str = Field(
        min_length=1,
        description=(
            "a specific, countable thing someone could go and check. Not 'if the "
            "market changes'"
        ),
    )


class DraftSlide(BaseModel):
    name: str = Field(min_length=1)
    headline: str = Field(min_length=1, description="the one sentence this slide argues")
    finding_numbers: list[int] = Field(
        default_factory=list,
        description=(
            "the numbers of the findings above that belong on this slide. You may "
            "only select from them — you cannot write a finding, because you have "
            "read no sources"
        ),
    )
    assumptions: list[DraftAssumption] = Field(default_factory=list)
    gaps: list[str] = Field(
        default_factory=list, description="what only the founder can supply for this slide"
    )


class DraftDeck(BaseModel):
    slides: list[DraftSlide] = Field(min_length=1)
    ask: DraftAssumption | None = Field(
        default=None, description="the raise, what it assumes, and what would disprove it"
    )
    unit_economics: list[DraftAssumption] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class PitchResult:
    deck: PitchDeck
    #: Finding numbers the model selected that no upstream report answers to.
    #: Reported for the same reason discards are elsewhere: a run that reached
    #: for evidence it did not have should be visible as such.
    dropped_findings: list[int] = field(default_factory=list)


SYSTEM_PROMPT = """You are assembling an investor pitch for one idea, from \
research that has already been done and verified.

You have read no sources. You cannot cite anything. The numbered findings \
below are the only evidence available to you, and you select from them by \
number — you may not write a new one.

Rules:
- Anything you conclude that is not one of those findings is an assumption. \
State what it rests on and what observation would prove it wrong. A specific, \
countable thing someone could check, not "if the market changes".
- Some slides have no findings available and never will: traction, team and \
the ask are facts about this founder's company, which does not exist yet. Name \
what is missing in gaps rather than filling it. A deck that invents traction \
is not a draft of anything.
- A slide resting on assumptions alone is a legitimate outcome, and is counted \
and reported. Do not pad one with a finding that is about something else.
- Every slide gets a headline: the one sentence it argues."""


class Pitch:
    """Compose a deck from what the other specialists found. Spec P7."""

    def __init__(self, *, model) -> None:
        self._model = model

    def assemble(
        self,
        *,
        idea: Idea,
        memory: MemorySlice,
        research: ResearchDossier,
        competition: CompetitorMap,
        execution: ExecutionPlan | None = None,
    ) -> PitchResult:
        available = _available_findings(research, competition, execution)
        draft = self._model.structured(
            tier=Tier.STRONG,
            schema=DraftDeck,
            system=SYSTEM_PROMPT,
            user=_prompt(idea, memory, research, competition, execution, available),
            requires={Capability.STRUCTURED_OUTPUT, Capability.LONG_CONTEXT},
        )
        return _assemble(draft, idea, research, competition, available)


def _available_findings(
    research: ResearchDossier,
    competition: CompetitorMap,
    execution: ExecutionPlan | None,
) -> list[Finding]:
    """Every verified finding this run has, in one numbered order.

    Numbered the way sources are numbered, and for the same reason: the model
    points at one rather than paraphrasing it, so a finding that did not
    survive verification upstream is not something it can put on a slide.
    """
    findings = [*research.findings, *competition.findings]
    if execution is not None:
        findings.extend(execution.findings)
    return findings


def _assemble(
    draft: DraftDeck,
    idea: Idea,
    research: ResearchDossier,
    competition: CompetitorMap,
    available: list[Finding],
) -> PitchResult:
    dropped: list[int] = []
    slides: list[Slide] = []

    for drafted in draft.slides:
        selected: list[Finding] = []
        for number in drafted.finding_numbers:
            if 1 <= number <= len(available):
                selected.append(available[number - 1])
            else:
                # Forgiven the way ``sourcing.verify`` forgives an out-of-range
                # citation: one bad number costs that finding, not the slide it
                # was going on and not the deck it was going in.
                dropped.append(number)
        slides.append(
            Slide(
                name=drafted.name,
                headline=drafted.headline,
                findings=selected,
                assumptions=[_assumption(a) for a in drafted.assumptions],
                gaps=drafted.gaps,
            )
        )

    return PitchResult(
        deck=PitchDeck(
            findings=available,
            sources=_sources(research, competition),
            confidence=draft.confidence,
            open_questions=draft.open_questions,
            idea_title=idea.title,
            slides=slides,
            narrowing=research.narrowing,
            ask=_assumption(draft.ask) if draft.ask else None,
            unit_economics=[_assumption(a) for a in draft.unit_economics],
        ),
        dropped_findings=dropped,
    )


def _sources(research: ResearchDossier, competition: CompetitorMap) -> list[Source]:
    """Every page either specialist fetched, each listed once.

    ``gather_many`` dedupes within one agent's run, and the two agents run
    separately — so a page they both found arrives here twice. A live run had
    exactly that, and the deck printed the same URL under the same number in
    its source list, which in a numbered list reads as two sources agreeing.

    Deduped by id rather than by content hash: these are stored ``Source``
    rows, and the store already assigned one id per distinct page.
    """
    seen: dict[uuid.UUID, Source] = {}
    for source in (*research.sources, *competition.sources):
        seen.setdefault(source.id, source)
    return list(seen.values())


def _assumption(draft: DraftAssumption) -> Assumption:
    return Assumption(
        claim=draft.claim, rests_on=draft.rests_on, falsified_by=draft.falsified_by
    )


def _prompt(
    idea: Idea,
    memory: MemorySlice,
    research: ResearchDossier,
    competition: CompetitorMap,
    execution: ExecutionPlan | None,
    available: list[Finding],
) -> str:
    from founder.agents.sourcing import context_block

    findings = "\n".join(
        f"[finding {index}] {finding.claim}"
        for index, finding in enumerate(available, start=1)
    ) or "(none — every slide will rest on assumptions, and should say so)"

    competitors = "\n".join(
        f"  {c.name} — {c.what_they_do}"
        + (f", {c.pricing}" if c.pricing else "")
        + (f", raised {c.funding.amount:,.0f}" if c.funding and c.funding.amount else "")
        for c in competition.competitors
    )
    pricing = f"\n\nPricing hypothesis: {execution.pricing_hypothesis}" if execution else ""

    return (
        f"{context_block(memory)}Idea: {idea.title} — {idea.one_liner}\n\n"
        f"Slides to produce, in this order: {', '.join(SLIDE_NAMES)}\n\n"
        f"{_sizing_block(research.narrowing)}\n\n"
        f"Competitors found:\n{competitors or '  (none found)'}{pricing}\n\n"
        f"Verified findings:\n{findings}"
    )


def _sizing_block(narrowing: MarketNarrowing | None) -> str:
    """What is known about the size of this thing, or that nothing is.

    The absence is stated rather than left as a missing section. An empty
    heading reads to a model as an invitation; a sentence saying the market was
    never stated reads as a constraint.
    """
    if narrowing is None:
        return (
            "No serviceable market was computed, because the founder's market "
            "was not stated. Say so on the Market slide rather than estimating one."
        )

    lines = [
        f"SOM: {narrowing.som.value:,.0f} ({narrowing.som.share_of_sam:.0%} of SAM), "
        f"assumed: {narrowing.som.assumption.claim}"
    ]
    if narrowing.growth is not None:
        lines.append(f"Growth: {narrowing.growth.cagr:.1%} CAGR over {narrowing.growth.period}")
    return "\n".join(lines)

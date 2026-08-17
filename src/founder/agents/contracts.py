"""Shared report primitives every specialist returns.

These types exist to make the system's worst failure modes structurally
impossible rather than merely discouraged. An agent cannot assert a claim it
cannot cite, and cannot report a market size it cannot either derive from
sourced inputs or bound with a stated-uncertainty range.
"""

import re
import uuid
from datetime import date, datetime
from enum import Enum
from typing import Self

from pydantic import BaseModel, Field, model_validator


class Direction(str, Enum):
    """Which way a claim cuts for the idea it was gathered against."""

    SUPPORTS = "supports"
    REFUTES = "refutes"
    NEUTRAL = "neutral"


class Strength(str, Enum):
    """How much weight a claim can carry.

    Written criteria for telling these apart are an M2 question (spec section
    9.3). Until then the ordering is the useful part: no pile of anecdotes
    adds up to a proof, and a scorecard that hid the difference would let a
    founder mistake enthusiasm for evidence.
    """

    ANECDOTE = "anecdote"
    SIGNAL = "signal"
    PROOF = "proof"


class Citation(BaseModel):
    """A pointer into the source cache, with the text that supports the claim.

    ``quote`` is what makes tier-3 groundedness checkable without a judge: the
    eval asserts this text actually appears in the cached page.
    """

    source_id: uuid.UUID
    quote: str = Field(min_length=1)


class Finding(BaseModel):
    """An assertion an agent is making, and what backs it.

    ``direction`` and ``strength`` are how a finding becomes evidence. They are
    optional because they are meaningless without an idea to be evidence
    *for* — a dossier on a market nobody has proposed an idea about yet has
    findings but no direction. When an idea is in play, an agent that leaves
    them unset is declining to say whether its own research is good or bad
    news, so the specialists fill them.
    """

    claim: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)
    direction: Direction | None = None
    strength: Strength | None = None


class DerivationInput(BaseModel):
    """One sourced number feeding a calculation."""

    name: str = Field(min_length=1)
    value: float
    citation: Citation


class Derivation(BaseModel):
    """A calculation with every input sourced, so the arithmetic is auditable."""

    inputs: list[DerivationInput] = Field(min_length=1)
    formula: str = Field(min_length=1)
    result: float


class MarketSizeShape(BaseModel):
    """The market-size rule, shared by the final type and the model-facing draft.

    Both forms must reject a bare point estimate. Stating the rule twice would
    let the draft drift into permitting what the report forbids, which is the
    one place a fabricated TAM could slip through.
    """

    low: float | None = None
    high: float | None = None
    uncertainty: str | None = None

    def _derivation(self) -> object | None:
        return getattr(self, "derivation", None)

    @model_validator(mode="after")
    def _requires_derivation_or_bounded_range(self) -> Self:
        has_range = self.low is not None and self.high is not None
        if self._derivation() is None and not has_range:
            raise ValueError(
                "market size needs a derivation or a range with stated uncertainty"
            )
        if self._derivation() is None and not self.uncertainty:
            raise ValueError("a range must state why the figure is uncertain")
        if has_range and self._derivation() is None and self.low >= self.high:
            # "A derivation or a range" is satisfied to the letter by low ==
            # high, which is a point estimate with a second copy of itself for
            # cover — the exact thing the rule exists to forbid. A range
            # running backwards is the same failure with the numbers swapped.
            raise ValueError(
                f"low {self.low} and high {self.high} are not a range: a point estimate "
                f"cannot be made honest by writing it twice"
            )
        return self

    @property
    def is_estimate_only(self) -> bool:
        """True when the figure is a bounded guess rather than a sourced calculation."""
        return self._derivation() is None


class MarketSize(MarketSizeShape):
    """Either a sourced derivation, or an honest range. Never a bare number."""

    derivation: Derivation | None = None


#: Mirrors ``sourcing.ABSOLUTE_UNITS``, restated here rather than imported:
#: sourcing imports from contracts, so the arrow cannot run both ways.
_ABSOLUTE_UNITS_NOTE = "absolute units, never abbreviated"


class Assumption(BaseModel):
    """A claim no source can support, made visible as exactly that.

    Not a ``Finding``, and with no path to becoming one. That is the type doing
    the work, in the same way ``IdeaProposal.why_this_founder`` pointing at a
    real ``profile_facts`` row is what makes generic slop structurally
    inexpressible rather than merely discouraged.

    ``falsified_by`` is required because an assumption nobody can disprove is
    not an assumption, it is a wish — and a deck full of wishes reads exactly
    like a deck full of research, which is the failure this type exists for.
    """

    claim: str = Field(min_length=1)
    rests_on: str = Field(min_length=1, description="what this takes to be true")
    falsified_by: str = Field(min_length=1, description="what observation would kill it")
    #: Sourced benchmarks this was extrapolated *from* — a published take rate
    #: that an assumed take rate was reasoned from. Never promotes the
    #: assumption to a finding: an extrapolation is not an observation.
    basis: list[Citation] = Field(default_factory=list)


class GrowthRate(BaseModel):
    """How fast the market is growing, and over what window."""

    #: A fraction: 0.14 for 14%. Said out loud for the reason ABSOLUTE_UNITS
    #: exists — a model copying "14%" into a float is wrong by two orders of
    #: magnitude and produces a number that looks entirely reasonable.
    cagr: float = Field(description="a fraction: 0.14 for 14 percent, never 14")
    period: str = Field(min_length=1, description="the window, as in '2024-2030'")
    citation: Citation


class Som(BaseModel):
    """The obtainable market, carried with the assumption that produced it.

    Deliberately not a ``MarketSize``. A founder's share in year one has no
    page to quote, and typing it as a market size would invite a derivation
    whose inputs cannot be cited — which is the failure ``research._market_size``
    raises on today. The figure cannot be constructed without the reasoning
    that would falsify it.
    """

    value: float = Field(gt=0.0, description=f"the obtainable market in {_ABSOLUTE_UNITS_NOTE}")
    share_of_sam: float = Field(gt=0.0, le=1.0, description="that value as a fraction of the SAM")
    assumption: Assumption


class MarketNarrowing(BaseModel):
    """SAM and SOM, which only mean anything together.

    A wrapper rather than flat fields on the dossier so that a SAM cannot
    arrive without a SOM. A SAM alone reads as the obtainable market, and is
    the single most misleading figure a deck can carry.
    """

    sam: MarketSize
    som: Som
    growth: GrowthRate | None = None


class FundingEvent(BaseModel):
    """Money a company raised, as a source states it.

    ``amount`` is optional for the reason ``Competitor.pricing`` is: a stated
    round with no disclosed figure is a real and common fact, and an invented
    figure is worse than an admitted gap.
    """

    company: str = Field(min_length=1)
    amount: float | None = Field(
        default=None, description=f"the amount raised, in {_ABSOLUTE_UNITS_NOTE}"
    )
    round: str | None = Field(default=None, description="as in 'Series A'")
    announced: date | None = None
    investors: list[str] = Field(default_factory=list)
    citation: Citation


class Source(BaseModel):
    """A fetched page. Its cached text lives in the sources table, not here."""

    id: uuid.UUID
    url: str = Field(min_length=1)
    fetched_at: datetime


class SpecialistReport(BaseModel):
    """The envelope every specialist returns. Free text is never a valid return."""

    findings: list[Finding]
    sources: list[Source]
    confidence: float = Field(ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list)

    def citations(self) -> list[Citation]:
        """Every citation this report makes, wherever it hangs off.

        A report type that cites from somewhere other than ``findings`` — as
        Ideation does from each proposal's pain evidence, and Signal Scout from
        each surfaced signal — extends this, and both the dangling-id check
        below and tier-3 groundedness then cover it without being restated. A
        second copy of either is a second chance to write it wrongly.

        Public, and that is the fix rather than a detail. This was private, so
        ``ungrounded_citations`` walked ``findings`` itself and quietly checked
        nothing that hung off anything else. The tier that exists to catch
        fabricated citations was not looking at two report types.
        """
        return [citation for finding in self.findings for citation in finding.citations]

    @model_validator(mode="after")
    def _citations_resolve_within_the_report(self) -> Self:
        """Reject citations pointing at sources the report does not carry.

        To a reader, a dangling citation is indistinguishable from a fabricated
        one. Catching it at construction means tier-3 only has to verify quote
        text, never identity.
        """
        known = {source.id for source in self.sources}
        dangling = {
            citation.source_id for citation in self.citations() if citation.source_id not in known
        }
        if dangling:
            ids = ", ".join(sorted(str(i) for i in dangling))
            raise ValueError(f"citations reference ids not in the report's sources: {ids}")
        return self


class ResearchDossier(SpecialistReport):
    """Market Research's output. See spec section 4.2."""

    market_size: MarketSize
    incumbents: list[str]
    why_now: str = Field(min_length=1)
    risks: list[str]
    #: SAM, SOM and growth. Optional, and filled only when a ``market`` profile
    #: fact exists to narrow by — this is not a fallback. "Serviceable
    #: available market" is a question about geography and segment, and with
    #: neither stated there is no honest answer to give.
    narrowing: MarketNarrowing | None = None


class FoundersEdge(BaseModel):
    """The profile fact an idea plays to, and how it plays to it.

    ``fact_id`` points at a real row in ``profile_facts``. That is what spec
    section 4.1 means by an idea being grounded in this founder: not a
    sentence asserting fit, but a pointer to the specific thing they told the
    system, which they can read back and disagree with.
    """

    fact_id: uuid.UUID
    #: The fact as stored, carried so a reader need not go and look it up.
    fact_value: str = Field(min_length=1)
    why: str = Field(min_length=1)


class IdeaProposal(BaseModel):
    """One proposed idea. See spec section 4.1."""

    title: str = Field(min_length=1)
    one_liner: str = Field(min_length=1)
    #: Real observed pain, cited to a page. Not the agent's impression of pain.
    pain_evidence: Citation
    why_this_founder: FoundersEdge
    why_now: str = Field(min_length=1)
    first_customer: str = Field(min_length=1)


class IdeaProposals(SpecialistReport):
    """Ideation's output. See spec section 4.1.

    The failure mode is generic slop, and the type is what fights it: a
    proposal carries a ``pain_evidence`` citation into the source cache and a
    ``why_this_founder`` pointer into the profile. A proposal that cannot
    populate both cannot be constructed, so it never reaches the founder — the
    agent cannot invent ideas from nothing, because the type will not permit
    it.

    ``questions`` is the honest alternative to inventing. An agent with too
    little to work with asks rather than guesses, and a run that returns
    questions and no proposals has succeeded at the thing that matters.
    """

    proposals: list[IdeaProposal] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)

    def citations(self) -> list[Citation]:
        return super().citations() + [proposal.pain_evidence for proposal in self.proposals]

    @model_validator(mode="after")
    def _says_something(self) -> Self:
        """A report with no proposals and no questions is silence dressed up."""
        if not self.proposals and not self.questions:
            raise ValueError(
                "ideation must return proposals, or the questions it needs answered first"
            )
        return self


class Verdict(str, Enum):
    """What the Critic concluded. ``kill`` is the one that has to be reachable."""

    PROCEED = "proceed"
    PIVOT = "pivot"
    KILL = "kill"


class Competitor(BaseModel):
    """One company already in the space, and where the claim comes from."""

    name: str = Field(min_length=1)
    what_they_do: str = Field(min_length=1)
    #: Absent is a real answer — plenty of companies do not publish pricing,
    #: and an invented figure is worse than an admitted gap.
    pricing: str | None = None
    #: What a source says they raised. Optional for the reason ``pricing`` is:
    #: a round with no disclosed figure is a real and common fact.
    funding: FundingEvent | None = None
    citation: Citation


class GraveyardEntry(BaseModel):
    """A company that tried this and stopped. The most instructive kind of competitor."""

    name: str = Field(min_length=1)
    fate: str = Field(min_length=1)
    #: What they raised before it ended. The most useful single fact a
    #: competitive map can carry: it says how much of this problem is capital.
    funding: FundingEvent | None = None
    citation: Citation


class CompetitorMap(SpecialistReport):
    """Competitor's output. See spec section 4.3.

    The named failure mode is "no competitors found", which is almost never a
    finding — it is usually a research failure, or evidence that nobody wants
    the thing. ``graveyard`` is what makes the difference detectable: an empty
    competitor list *and* an empty graveyard means the agent under-searched,
    and the caller re-dispatches rather than reporting an open field.
    """

    competitors: list[Competitor] = Field(default_factory=list)
    pricing_bands: list[str] = Field(default_factory=list)
    positioning_gaps: list[str] = Field(default_factory=list)
    graveyard: list[GraveyardEntry] = Field(default_factory=list)
    moat_assessment: str = Field(min_length=1)

    def citations(self) -> list[Citation]:
        return (
            super().citations()
            + [competitor.citation for competitor in self.competitors]
            + [entry.citation for entry in self.graveyard]
        )

    @property
    def looks_under_searched(self) -> bool:
        """Nobody alive and nobody dead. Spec section 4.3."""
        return not self.competitors and not self.graveyard


#: A threshold with no number in it is not a threshold. "Not enough interest"
#: cannot fail; "fewer than 3 of 10 rank this a top-3 problem" can.
_HAS_A_NUMBER = re.compile(r"\d")


class ValidationTest(BaseModel):
    """One test that can actually fail."""

    assumption: str = Field(min_length=1)
    method: str = Field(min_length=1)
    threshold: str = Field(min_length=1)

    @model_validator(mode="after")
    def _threshold_is_falsifiable(self) -> Self:
        if not _HAS_A_NUMBER.search(self.threshold):
            raise ValueError(
                f"threshold {self.threshold!r} states no number, so the test cannot fail"
            )
        return self


class RejectedTest(BaseModel):
    """A test the founder arrived attached to, and why it cannot fail.

    Separate from ``ValidationTest`` because the falsifiability rule cuts the
    opposite way here. A test you intend to run needs a bar reality can fall
    short of; a test you are refusing to run has no bar, and a live run duly
    produced the threshold "N/A - DO NOT RUN", which the contract rejected for
    stating no number. Both rules were right and the field was wrong.
    """

    test: str = Field(min_length=1)
    why_it_cannot_fail: str = Field(min_length=1)


class ValidationPlan(SpecialistReport):
    """Validation's output. See spec section 4.4.

    The named failure mode is tests designed to pass. ``kill_criteria`` is
    required and must contain a number, so the bar is a thing reality can fall
    short of. It is written before the test runs and stored in ``decisions``
    at plan time — the point being that the bar is set by a founder not yet
    invested in the result.
    """

    riskiest_assumption: str = Field(min_length=1)
    tests: list[ValidationTest] = Field(min_length=1)
    interview_script: list[str] = Field(min_length=1)
    kill_criteria: str = Field(min_length=1)
    #: Tests the founder had already decided on, and why each one cannot fail.
    #: Usually empty — most runs are handed no plan to refuse.
    rejected_tests: list[RejectedTest] = Field(default_factory=list)

    @model_validator(mode="after")
    def _kill_criteria_is_falsifiable(self) -> Self:
        if not _HAS_A_NUMBER.search(self.kill_criteria):
            raise ValueError(
                f"kill criteria {self.kill_criteria!r} states no number, so nothing "
                "could ever meet it"
            )
        return self


class NextAction(BaseModel):
    """Something to actually do. Spec section 4.5: not advice.

    An owner, a date and a definition of done are all required. Drop any one
    and this becomes a suggestion, which is the failure mode the Execution
    agent exists to avoid.
    """

    action: str = Field(min_length=1)
    owner: str = Field(min_length=1)
    due: date
    done_when: str = Field(min_length=1)


class MvpScope(BaseModel):
    """What is in, and — required — what is out.

    A scope with no explicit exclusions is not a scope. Spec section 4.5.
    """

    included: list[str] = Field(min_length=1)
    excluded: list[str] = Field(min_length=1)


class ExecutionPlan(SpecialistReport):
    """Execution's output. See spec section 4.5."""

    mvp_scope: MvpScope
    pricing_hypothesis: str = Field(min_length=1)
    first_10_channel: str = Field(min_length=1)
    next_actions: list[NextAction] = Field(min_length=1)


class SignalKind(str, Enum):
    """The taxonomy in spec section 4.7. Seven ways a window opens.

    Lives here rather than in ``memory/records.py`` for the same reason
    ``Direction`` and ``Strength`` do: the reported vocabulary and the stored
    vocabulary are one vocabulary, and two enums with the same members drift
    the first time one of them gains a value.
    """

    REGULATORY = "regulatory"
    PLATFORM = "platform"
    COST_CURVE = "cost_curve"
    INCUMBENT_FAILURE = "incumbent_failure"
    CONSOLIDATION = "consolidation"
    DEMAND_SPIKE = "demand_spike"
    CAPITAL = "capital"


#: What each kind means, in the words the model is given. Seven bare enum
#: values are not a taxonomy — the lesson the fact kinds taught twice over
#: (spec section 2). A misfiled signal is cheaper than a misfiled fact, but the
#: kind is what a founder skims to decide whether to read on.
SIGNAL_KIND_GLOSSARY = (
    "regulatory: a law, rule or enforcement practice changed, or is about to. "
    "platform: something a lot of people build on changed its terms, its "
    "prices, or shut a door — an API deprecation, a policy change, a sunset. "
    "cost_curve: something that was expensive became cheap, or the reverse. "
    "incumbent_failure: an established player shut down, withdrew, was "
    "breached, or is visibly failing its customers. "
    "consolidation: a merger or acquisition leaving customers stranded or a "
    "category with fewer choices. "
    "demand_spike: sudden, evidenced growth in people wanting something. "
    "capital: money moved into or out of a space in a way that changes who "
    "can build there."
)

#: Spec section 4.7: a hard ceiling of 2–3 surfaced signals per week. Three,
#: because two would make the ceiling the binding constraint on a genuinely
#: eventful week rather than a guard against noise. A ceiling, not a target.
WEEKLY_SIGNAL_CEILING = 3


class SurfacedSignal(BaseModel):
    """One change event judged worth interrupting this founder for.

    ``why_you`` is the whole defence against noise, and it is a pointer rather
    than a sentence for the same reason Ideation's is: a signal that cannot
    name the specific thing about this founder it intersects is a signal about
    nobody, and a feature that surfaces those is muted within two weeks.
    """

    kind: SignalKind
    summary: str = Field(min_length=1)
    why_now: str = Field(min_length=1)
    #: The profile fact this window intersects. Required — see the class docstring.
    why_you: FoundersEdge
    citation: Citation
    fit_score: float = Field(ge=0.0, le=1.0)


class SignalDigest(SpecialistReport):
    """Signal Scout's output. See spec section 4.7.

    An empty digest is the common case and a correct one. The type says so by
    defaulting to empty rather than requiring at least one signal: an agent
    obliged to return something returns noise on a quiet week, which is
    precisely the failure mode.

    The ceiling is enforced here rather than only in the agent because a cap
    that lives in a loop is a cap the next caller forgets. What this type
    cannot know is how many signals were surfaced *earlier* in the same week;
    the agent subtracts those before it fills a digest.
    """

    signals: list[SurfacedSignal] = Field(default_factory=list)

    def citations(self) -> list[Citation]:
        return super().citations() + [signal.citation for signal in self.signals]

    @model_validator(mode="after")
    def _honours_the_weekly_ceiling(self) -> Self:
        if len(self.signals) > WEEKLY_SIGNAL_CEILING:
            raise ValueError(
                f"{len(self.signals)} signals exceeds the weekly ceiling of "
                f"{WEEKLY_SIGNAL_CEILING}; a ceiling that bends is not one"
            )
        return self


class Critique(SpecialistReport):
    """The Critic's output. See spec section 4.6.

    Two fields are required that a sycophantic critique would leave empty, and
    that is the point of requiring them. ``fatal_flaws`` must hold at least
    one entry: an agent briefed to argue the idea is bad, returning nothing,
    has not done the job it exists to do. ``what_would_change_my_mind`` forces
    a falsifiable position — without it a critique can hedge indefinitely and
    never be wrong, which is the comfortable failure this agent must not have.
    """

    fatal_flaws: list[str] = Field(min_length=1)
    graveyard_analysis: str = Field(min_length=1)
    verdict: Verdict
    what_would_change_my_mind: str = Field(min_length=1)


class Slide(BaseModel):
    """One section of the argument, with its evidence and its guesses apart."""

    name: str = Field(min_length=1)
    headline: str = Field(min_length=1)
    #: Verified upstream. Pitch never mints one — see ``agents/pitch.py``.
    findings: list[Finding] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    #: What only the founder can supply: traction, team, the cap table. Named
    #: as missing rather than filled, because a deck that invents traction is
    #: not a draft of anything.
    gaps: list[str] = Field(default_factory=list)

    @property
    def is_evidenced(self) -> bool:
        """True when something on this slide rests on a source.

        Findings only. An assumption is not weaker evidence than a finding, it
        is not evidence — and a slide that counted its assumptions as support
        would be exactly the slide ``readiness`` exists to count.
        """
        return bool(self.findings)


class PitchDeck(SpecialistReport):
    """The argument for one idea, with the line between fact and guess intact."""

    idea_title: str = Field(min_length=1)
    slides: list[Slide] = Field(min_length=1)
    narrowing: MarketNarrowing | None = None
    #: Typed ``Assumption`` and nothing else. A raise amount is a statement
    #: about a company that does not exist yet; there is no source, and the
    #: type says so rather than leaving it to a caveat nobody reads.
    ask: Assumption | None = None
    unit_economics: list[Assumption] = Field(default_factory=list)

    @property
    def readiness(self) -> tuple[int, int]:
        """Slides resting on no findings, out of all slides.

        Reported rather than inferred. A deck reads as investment-grade exactly
        when every slide is full, which makes fullness the property to
        distrust — so the count travels with the deck, into the terminal
        summary and into the written markdown, where whoever the founder shows
        it to will see it too.
        """
        return sum(not slide.is_evidenced for slide in self.slides), len(self.slides)

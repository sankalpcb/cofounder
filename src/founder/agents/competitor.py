"""Competitor — map who exists, what they charge, where the gap is.

Brief: spec section 4.3. The named failure mode is **"no competitors found"**,
which is almost never a finding. It is usually a research failure, and
occasionally evidence that nobody wants the thing — and those two readings
point in opposite directions, so reporting an open field when the truth is
either one is the expensive mistake.

The graveyard is what separates them. A space with live competitors is
crowded; a space with only dead ones has been tried and does not work; a space
with neither has not been searched properly. So ``graveyard`` is a required
part of the map rather than a nice extra, and a run that comes back with
nothing alive *and* nothing dead reports itself as under-searched instead of
as an opportunity.

The re-dispatch that follows is the caller's decision, not this agent's. An
agent that retried itself would hide how hard it had to look.
"""

import uuid
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from founder.agents.contracts import (
    Competitor,
    CompetitorMap,
    Finding,
    FundingEvent,
    GraveyardEntry,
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
    Store,
    gather_many,
    mine,
    number_sources,
    resolve,
    verify,
)
from founder.memory.slice import MemorySlice
from founder.models import Capability, Tier

AGENT_NAME = "competitor"

CompetitorError = SourcingError


class DraftFunding(BaseModel):
    company: str = Field(min_length=1)
    amount: float | None = Field(
        default=None,
        description=f"the amount raised in {ABSOLUTE_UNITS}, if a source states one",
    )
    round: str | None = Field(default=None, description="as in 'Series A', if a source says")
    investors: list[str] = Field(default_factory=list)
    citation: DraftCitation


#: What to say about funding, on a competitor and on a company that died. The
#: same words in both places: two phrasings of one instruction drift, and the
#: graveyard is where the instruction matters most.
_FUNDING_DESCRIPTION = (
    "what they raised, if a source says. Null when none does. For a dead "
    "company this is the most useful thing on the page: money raised before "
    "shutting down says how much of this problem is capital"
)


class DraftCompetitor(BaseModel):
    name: str = Field(min_length=1)
    what_they_do: str = Field(min_length=1)
    pricing: str | None = Field(
        default=None,
        description=(
            "what they charge, if a source says. Null when no source does — an "
            "invented price is worse than an admitted gap"
        ),
    )
    funding: DraftFunding | None = Field(default=None, description=_FUNDING_DESCRIPTION)
    citation: DraftCitation


class DraftGraveyardEntry(BaseModel):
    name: str = Field(min_length=1)
    fate: str = Field(
        min_length=1, description="what happened to them — shut down, acquired, pivoted — and why"
    )
    funding: DraftFunding | None = Field(default=None, description=_FUNDING_DESCRIPTION)
    citation: DraftCitation


class DraftCompetitorMap(BaseModel):
    """What the model is asked for. See spec section 4.3."""

    findings: list[DraftFinding] = Field(default_factory=list)
    competitors: list[DraftCompetitor] = Field(
        description="companies currently doing this or close to it, each cited"
    )
    graveyard: list[DraftGraveyardEntry] = Field(
        description=(
            "companies that tried this and stopped — shut down, acquired for parts, or "
            "pivoted away. Required thinking: an empty graveyard alongside no live "
            "competitors means the search failed, not that the field is open"
        )
    )
    pricing_bands: list[str] = Field(
        description="the price points this market clusters at, as ranges with what sits in each"
    )
    positioning_gaps: list[str] = Field(
        description="what nobody in the list above is doing, and who is underserved by that"
    )
    moat_assessment: str = Field(
        min_length=1,
        description=(
            "what would stop the incumbents copying a new entrant within a year. "
            "'Nothing obvious' is a legitimate and useful answer"
        ),
    )
    confidence: float = Field(ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class CompetitorResult:
    map: CompetitorMap
    discarded: list[Finding] = field(default_factory=list)
    #: Claims that cited a source number no page in this run answers to.
    fabricated: list[str] = field(default_factory=list)
    #: Entries dropped because their quote was not in the page they cited.
    dropped_entries: list[str] = field(default_factory=list)
    #: What the cheap reading pass read and what it kept.
    mining: Mining = field(default_factory=Mining)

    @property
    def under_searched(self) -> bool:
        """Nobody alive, nobody dead, and nothing lost getting here.

        The qualifier is the whole point, and a live tier-5 run is what added
        it. An empty map has two causes that call for opposite responses: the
        search did not find the companies, or it found them and the reading
        threw them away. Reporting both as under-searched sends the founder to
        broaden a search that already returned the right page.
        """
        return self.map.looks_under_searched and not self.dropped_entries

    @property
    def misread(self) -> bool:
        """The sources named companies, and not one survived its own quote.

        The failure the model actually commits: handed a page naming three
        companies, it returned two that were not on it, with quotes that were
        in no source. The quote check dropped both — working exactly as
        designed — and left a map that is empty for a reason no amount of
        searching will fix.
        """
        return self.map.looks_under_searched and bool(self.dropped_entries)


SYSTEM_PROMPT = """You are mapping the competitive landscape for an idea, from \
numbered sources.

Rules:
- Every competitor and every graveyard entry cites a source by number, with a \
quote copied verbatim from it. Quotes are checked; an invented one drops the \
entry.
- "No competitors" is almost never true. If you cannot find live ones, look \
harder for dead ones: companies that tried this and shut down, got acquired \
for parts, or pivoted away. A field with neither has not been searched, and \
saying so is more useful than reporting an open goal.
- Do not invent pricing. Leave it null unless a source states it.
- Record what a company raised when a source states it, quoting that source. \
For a company in the graveyard this is the most useful fact available: money \
raised before shutting down says how much of this problem is capital.
- Positioning gaps must be things nobody in your own list is doing. A gap you \
name while listing a company that fills it is not a gap."""


class CompetitorAgent:
    """Map the competition. Spec section 4.3."""

    def __init__(self, *, search: Search, model: Model, store: Store) -> None:
        self._search = search
        self._model = model
        self._store = store

    def map_competition(
        self,
        *,
        idea: str,
        founder_id: uuid.UUID,
        memory: MemorySlice | None = None,
        max_results: int = 8,
        broaden: bool = False,
    ) -> CompetitorResult:
        """Map who is in this space.

        ``broaden`` widens the query for a re-dispatch after an under-searched
        run. It is a parameter rather than an internal retry so that the
        caller — and the founder reading the output — can tell a thorough
        first pass from a second attempt.
        """
        queries = competitor_queries(idea, broaden=broaden)
        sources, bodies = gather_many(
            search=self._search,
            store=self._store,
            queries=queries,
            founder_id=founder_id,
            max_results=max_results,
        )
        # The cheap tier reads the pages; the strong tier maps what it kept.
        # Spec section 5. The miner is given the same question the search was
        # given, so a broadened second pass mines for the broadened question
        # rather than for the one that already came back empty.
        mining = mine(model=self._model, query=queries[0].text, sources=sources, bodies=bodies)
        draft = self._model.structured(
            tier=Tier.STRONG,
            schema=DraftCompetitorMap,
            system=SYSTEM_PROMPT,
            user=_prompt(idea, sources, mining.reading, memory),
            requires={Capability.STRUCTURED_OUTPUT, Capability.LONG_CONTEXT},
        )
        return self._assemble(draft, sources, bodies, mining)

    def _assemble(
        self, draft: DraftCompetitorMap, sources, bodies, mining: Mining
    ) -> CompetitorResult:
        verified = verify(draft.findings, sources, bodies)
        dropped: list[str] = []

        competitors = []
        for drafted in draft.competitors:
            citation = resolve(drafted.citation, sources)
            if not quote_is_supported(citation.quote, bodies.get(citation.source_id, "")):
                dropped.append(drafted.name)
                continue
            funding, invented = _funding(drafted.funding, sources, bodies)
            if invented:
                dropped.append(drafted.name)
                continue
            competitors.append(
                Competitor(
                    name=drafted.name,
                    what_they_do=drafted.what_they_do,
                    pricing=drafted.pricing,
                    funding=funding,
                    citation=citation,
                )
            )

        graveyard = []
        for drafted in draft.graveyard:
            citation = resolve(drafted.citation, sources)
            if not quote_is_supported(citation.quote, bodies.get(citation.source_id, "")):
                dropped.append(drafted.name)
                continue
            funding, invented = _funding(drafted.funding, sources, bodies)
            if invented:
                dropped.append(drafted.name)
                continue
            graveyard.append(
                GraveyardEntry(
                    name=drafted.name, fate=drafted.fate, funding=funding, citation=citation
                )
            )

        return CompetitorResult(
            map=CompetitorMap(
                findings=verified.kept,
                sources=sources,
                confidence=draft.confidence,
                open_questions=draft.open_questions,
                competitors=competitors,
                pricing_bands=draft.pricing_bands,
                positioning_gaps=draft.positioning_gaps,
                graveyard=graveyard,
                moat_assessment=draft.moat_assessment,
            ),
            discarded=verified.discarded,
            fabricated=verified.fabricated,
            dropped_entries=dropped,
            mining=mining,
        )


def _funding(
    draft: DraftFunding | None, sources, bodies
) -> tuple[FundingEvent | None, bool]:
    """Resolve a funding event. The flag says whether it failed its own quote.

    A failed quote drops the whole entry rather than only the funding. A
    company whose sourced claim was invented is not a company this run found,
    and keeping it minus its funding would present a fabrication as a partial
    success — which is worse than losing the entry, because it is invisible.
    """
    if draft is None:
        return None, False

    citation = resolve(draft.citation, sources)
    if not quote_is_supported(citation.quote, bodies.get(citation.source_id, "")):
        return None, True

    return (
        FundingEvent(
            company=draft.company,
            amount=draft.amount,
            round=draft.round,
            investors=draft.investors,
            citation=citation,
        ),
        False,
    )


def competitor_queries(idea: str, *, broaden: bool = False) -> list[Query]:
    """What to search for. The second pass asks a different first question.

    Repeating a query that already came back empty would return the same
    nothing. The broadened form drops the idea's own framing — which is
    usually what made it look novel — and hunts for the adjacent and the dead.

    Funding is its own query rather than folded into the first, because the two
    want different sources: pricing lives on a company's own pages, and a round
    lives in the week it was announced. It is asked on both passes — a
    broadened sweep is looking for the dead, and what the dead raised is the
    most useful thing about them.
    """
    funding = Query(f"{idea} funding round raised investors", topic="news", time_range="year")
    if broaden:
        return [
            Query(
                f"{idea} alternatives incumbents startups that shut down or pivoted "
                f"in this space"
            ),
            funding,
        ]
    return [Query(f"{idea} competitors pricing alternatives"), funding]


def _prompt(idea: str, sources, bodies, memory: MemorySlice | None) -> str:
    from founder.agents.sourcing import context_block

    return (
        f"{context_block(memory)}Idea: {idea}\n\n"
        f"Sources:\n\n{number_sources(sources, bodies)}"
    )

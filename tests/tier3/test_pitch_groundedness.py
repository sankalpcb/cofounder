"""Pitch composes findings; it must not corrupt them in transit.

Tier 3 is a string comparison, not a judge. Every finding that reaches a slide
came from an upstream report that already verified it, so the question here is
narrow and mechanical: did the composition preserve the quote and the source it
points at?

It is worth asking separately because a laundered claim is the one failure this
agent could commit that looks exactly like a good one. A paraphrase carrying an
inherited quote would pass every check upstream of here.
"""

import uuid
from datetime import datetime, timezone

import pytest

from founder.agents.contracts import (
    Citation,
    CompetitorMap,
    Direction,
    Finding,
    MarketSize,
    ResearchDossier,
    Source,
    Strength,
)
from founder.agents.groundedness import quote_is_supported, ungrounded_citations
from founder.agents.pitch import DraftDeck, DraftSlide, Pitch
from founder.memory.records import Idea, IdeaStatus
from founder.memory.slice import MemorySlice

pytestmark = pytest.mark.tier3

NOW = datetime(2026, 8, 17, tzinfo=timezone.utc)

PAIN_BODY = (
    "Parents told us they feel locked into term fees once the first month is paid."
)
PRICE_BODY = "Academies in the city charge between 6,000 and 9,000 rupees a term."


def _source(url: str) -> Source:
    return Source(id=uuid.uuid4(), url=url, fetched_at=NOW)


def _idea() -> Idea:
    return Idea(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        title="Hourly Coach Switch",
        one_liner="book coaches by the hour",
        status=IdeaStatus.EXPLORING,
        created_at=NOW,
    )


class ScriptedModel:
    def __init__(self, draft: DraftDeck):
        self._draft = draft

    def structured(self, **kwargs):
        return self._draft


def _fixture():
    """Two verified findings, their sources, and the pages they came from."""
    pain_source = _source("https://example.com/pain")
    price_source = _source("https://example.com/pricing")

    pain = Finding(
        claim="parents feel locked into term fees",
        citations=[Citation(source_id=pain_source.id, quote="locked into term fees")],
        direction=Direction.SUPPORTS,
        strength=Strength.ANECDOTE,
    )
    price = Finding(
        claim="a term costs 6,000 to 9,000 rupees",
        citations=[
            Citation(source_id=price_source.id, quote="between 6,000 and 9,000 rupees a term")
        ],
        direction=Direction.NEUTRAL,
        strength=Strength.SIGNAL,
    )

    dossier = ResearchDossier(
        findings=[pain],
        sources=[pain_source],
        confidence=0.4,
        market_size=MarketSize(low=1e6, high=9e6, uncertainty="unmeasured"),
        incumbents=[],
        why_now="cheap off-peak turf",
        risks=[],
    )
    competition = CompetitorMap(
        findings=[price],
        sources=[price_source],
        confidence=0.4,
        moat_assessment="nothing obvious",
    )
    bodies = {pain_source.id: PAIN_BODY, price_source.id: PRICE_BODY}
    return dossier, competition, bodies


def _assemble(draft: DraftDeck):
    dossier, competition, bodies = _fixture()
    result = Pitch(model=ScriptedModel(draft)).assemble(
        idea=_idea(),
        memory=MemorySlice(),
        research=dossier,
        competition=competition,
    )
    return result, bodies


def test_every_quote_on_every_slide_is_still_in_the_page_it_cites():
    result, bodies = _assemble(
        DraftDeck(
            slides=[
                DraftSlide(name="Problem", headline="parents are stuck", finding_numbers=[1]),
                DraftSlide(name="Business model", headline="undercut a term", finding_numbers=[2]),
            ],
            confidence=0.4,
        )
    )

    for slide in result.deck.slides:
        for finding in slide.findings:
            for citation in finding.citations:
                assert quote_is_supported(citation.quote, bodies[citation.source_id])


def test_the_deck_itself_has_no_ungrounded_citations():
    result, bodies = _assemble(
        DraftDeck(
            slides=[
                DraftSlide(name="Problem", headline="parents are stuck", finding_numbers=[1, 2])
            ],
            confidence=0.4,
        )
    )

    assert ungrounded_citations(result.deck, bodies) == []


def test_a_claim_reaches_the_slide_word_for_word():
    # The laundering check. Pitch selects by number and never restates, so the
    # claim on the slide is the claim the upstream agent verified — not a
    # rephrasing wearing that claim's citation.
    result, _ = _assemble(
        DraftDeck(
            slides=[
                DraftSlide(name="Problem", headline="parents are stuck", finding_numbers=[1])
            ],
            confidence=0.4,
        )
    )

    assert result.deck.slides[0].findings[0].claim == "parents feel locked into term fees"


def test_a_selected_finding_that_no_report_produced_reaches_no_slide():
    result, _ = _assemble(
        DraftDeck(
            slides=[DraftSlide(name="Problem", headline="invented", finding_numbers=[99])],
            confidence=0.4,
        )
    )

    assert result.deck.slides[0].findings == []
    assert result.dropped_findings == [99]


def test_a_slide_carrying_no_findings_still_resolves_its_sources():
    # The deck lists every source both specialists gathered, whether or not a
    # slide used it. A reader following up a claim needs the whole list.
    result, _ = _assemble(
        DraftDeck(
            slides=[DraftSlide(name="Team", headline="to write", gaps=["who is building this"])],
            confidence=0.2,
        )
    )

    assert len(result.deck.sources) == 2

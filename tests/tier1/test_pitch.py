"""Pitch composes. It never sources, so it can never quote, so it can never
mint a Finding — every conclusion it reaches itself is an Assumption by
construction rather than by discipline.

The tests below are that sentence, made checkable.
"""

import inspect
import uuid
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from founder.agents.contracts import (
    Assumption,
    Citation,
    CompetitorMap,
    Direction,
    Finding,
    PitchDeck,
    ResearchDossier,
    MarketSize,
    Slide,
    Source,
    Strength,
)
from founder.agents.pitch import (
    DraftAssumption,
    DraftDeck,
    DraftSlide,
    Pitch,
    SLIDE_NAMES,
)
from founder.memory.records import Idea, IdeaStatus
from founder.memory.slice import MemorySlice

pytestmark = pytest.mark.tier1

NOW = datetime(2026, 8, 17, tzinfo=timezone.utc)


def _source() -> Source:
    return Source(id=uuid.uuid4(), url="https://example.com/a", fetched_at=NOW)


#: Every report validates that its findings cite sources it also carries, so a
#: finding and its source are built together and travel together.
def _finding(claim: str = "the market grew") -> tuple[Finding, Source]:
    source = _source()
    finding = Finding(
        claim=claim,
        citations=[Citation(source_id=source.id, quote="grew 14% a year")],
        direction=Direction.NEUTRAL,
        strength=Strength.SIGNAL,
    )
    return finding, source


def _assumption() -> Assumption:
    return Assumption(
        claim="we take 2% in year one",
        rests_on="two turfs we already reach",
        falsified_by="under 40 paid bookings in the first quarter",
    )


def _deck(*slides: Slide, sources: list[Source] | None = None) -> PitchDeck:
    return PitchDeck(
        findings=[],
        sources=sources or [],
        confidence=0.5,
        idea_title="Hourly Coach Switch",
        slides=list(slides),
    )


def _idea() -> Idea:
    return Idea(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        title="Hourly Coach Switch",
        one_liner="book coaches by the hour",
        status=IdeaStatus.EXPLORING,
        created_at=NOW,
    )


def _dossier(*pairs: tuple[Finding, Source]) -> ResearchDossier:
    return ResearchDossier(
        findings=[finding for finding, _ in pairs],
        sources=[source for _, source in pairs],
        confidence=0.6,
        market_size=MarketSize(low=1e6, high=4e6, uncertainty="unmeasured"),
        incumbents=[],
        why_now="cheap turf hours",
        risks=[],
    )


def _map(*pairs: tuple[Finding, Source]) -> CompetitorMap:
    return CompetitorMap(
        findings=[finding for finding, _ in pairs],
        sources=[source for _, source in pairs],
        confidence=0.5,
        moat_assessment="nothing obvious",
    )


class FakeModel:
    def __init__(self, draft: DraftDeck):
        self._draft = draft
        self.calls: list[dict] = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        return self._draft


def _draft(*slides: DraftSlide, ask: DraftAssumption | None = None) -> DraftDeck:
    return DraftDeck(slides=list(slides), ask=ask, confidence=0.5)


def _drafted_assumption() -> DraftAssumption:
    return DraftAssumption(
        claim="we take 2% in year one",
        rests_on="two turfs we already reach",
        falsified_by="under 40 paid bookings in the first quarter",
    )


# ---------------------------------------------------------------- readiness


def test_readiness_counts_slides_resting_on_assumptions_alone():
    deck = _deck(
        Slide(name="Market", headline="growing", findings=[_finding()[0]]),
        Slide(name="Ask", headline="raising", assumptions=[_assumption()]),
        Slide(name="Model", headline="hourly", assumptions=[_assumption()]),
    )

    assert deck.readiness == (2, 3)


def test_an_empty_slide_counts_as_unevidenced():
    # A slide with nothing on it is not evidenced, and must not read as neutral.
    deck = _deck(Slide(name="Team", headline="to write", gaps=["who is building this"]))

    assert deck.readiness == (1, 1)


def test_a_slide_with_one_finding_is_evidenced_even_alongside_assumptions():
    deck = _deck(
        Slide(name="Market", headline="grew", findings=[_finding()[0]], assumptions=[_assumption()])
    )

    assert deck.readiness == (0, 1)


def test_a_deck_needs_at_least_one_slide():
    with pytest.raises(ValidationError):
        _deck()


def test_the_ask_is_an_assumption_and_nothing_else():
    assert PitchDeck.model_fields["ask"].annotation == (Assumption | None)


# ------------------------------------------------------------- the guarantee


def test_pitch_is_constructed_without_a_search_tool_or_a_store():
    # It composes reports; it does not fetch. Nothing in its constructor can.
    parameters = inspect.signature(Pitch.__init__).parameters

    assert "search" not in parameters
    assert "store" not in parameters


def test_the_draft_schema_gives_the_model_no_way_to_write_a_citation():
    # The whole guarantee in one assertion: a quote is not a thing this agent's
    # output schema can express, so a fabricated one cannot be returned.
    schema = repr(DraftDeck.model_json_schema())

    assert "citation" not in schema.lower()
    assert "quote" not in schema.lower()


def test_only_findings_that_arrived_from_upstream_reach_a_slide():
    available = [_finding("one"), _finding("two")]
    model = FakeModel(
        _draft(
            DraftSlide(name="Market", headline="grew", finding_numbers=[1, 99, 2]),
        )
    )

    result = Pitch(model=model).assemble(
        idea=_idea(),
        memory=MemorySlice(),
        research=_dossier(*available),
        competition=_map(),
    )

    assert [f.claim for f in result.deck.slides[0].findings] == ["one", "two"]
    assert result.dropped_findings == [99]


def test_a_bad_finding_number_costs_that_finding_and_not_the_slide():
    model = FakeModel(_draft(DraftSlide(name="Market", headline="grew", finding_numbers=[99])))

    result = Pitch(model=model).assemble(
        idea=_idea(),
        memory=MemorySlice(),
        research=_dossier(_finding("one")),
        competition=_map(),
    )

    assert len(result.deck.slides) == 1
    assert result.deck.slides[0].findings == []


def test_findings_from_both_specialists_are_selectable():
    model = FakeModel(_draft(DraftSlide(name="Market", headline="grew", finding_numbers=[1, 2])))

    result = Pitch(model=model).assemble(
        idea=_idea(),
        memory=MemorySlice(),
        research=_dossier(_finding("from research")),
        competition=_map(_finding("from competition")),
    )

    assert [f.claim for f in result.deck.slides[0].findings] == [
        "from research",
        "from competition",
    ]


def test_the_ask_becomes_an_assumption_on_the_deck():
    model = FakeModel(
        _draft(
            DraftSlide(name="Ask", headline="raising", assumptions=[_drafted_assumption()]),
            ask=_drafted_assumption(),
        )
    )

    result = Pitch(model=model).assemble(
        idea=_idea(), memory=MemorySlice(), research=_dossier(), competition=_map()
    )

    assert isinstance(result.deck.ask, Assumption)
    assert result.deck.ask.falsified_by.startswith("under 40")


def test_the_narrowing_travels_from_the_dossier_to_the_deck():
    from founder.agents.contracts import MarketNarrowing, Som

    dossier = _dossier()
    dossier.narrowing = MarketNarrowing(
        sam=MarketSize(low=1e6, high=4e6, uncertainty="unmeasured"),
        som=Som(value=80_000.0, share_of_sam=0.02, assumption=_assumption()),
    )
    model = FakeModel(_draft(DraftSlide(name="Market", headline="grew")))

    result = Pitch(model=model).assemble(
        idea=_idea(), memory=MemorySlice(), research=dossier, competition=_map()
    )

    assert result.deck.narrowing.som.value == 80_000.0


# ------------------------------------------------------------------- prompt


def test_the_prompt_numbers_the_findings_it_offers():
    model = FakeModel(_draft(DraftSlide(name="Market", headline="grew")))

    Pitch(model=model).assemble(
        idea=_idea(),
        memory=MemorySlice(),
        research=_dossier(_finding("clinics spend $1,200")),
        competition=_map(),
    )

    assert "[finding 1] clinics spend $1,200" in model.calls[0]["user"]


def test_the_prompt_says_so_when_there_is_no_evidence_at_all():
    # Otherwise an empty section reads to a model as licence to fill it.
    model = FakeModel(_draft(DraftSlide(name="Market", headline="unknown")))

    Pitch(model=model).assemble(
        idea=_idea(), memory=MemorySlice(), research=_dossier(), competition=_map()
    )

    assert "rest on assumptions" in model.calls[0]["user"]


def test_the_prompt_names_the_slides_to_produce():
    model = FakeModel(_draft(DraftSlide(name="Market", headline="grew")))

    Pitch(model=model).assemble(
        idea=_idea(), memory=MemorySlice(), research=_dossier(), competition=_map()
    )

    for name in SLIDE_NAMES:
        assert name in model.calls[0]["user"]


def test_the_prompt_says_no_sam_was_computed_when_there_is_none():
    model = FakeModel(_draft(DraftSlide(name="Market", headline="grew")))

    Pitch(model=model).assemble(
        idea=_idea(), memory=MemorySlice(), research=_dossier(), competition=_map()
    )

    assert "market was not stated" in model.calls[0]["user"]


def test_a_deck_cannot_carry_a_finding_whose_source_it_does_not_carry():
    # Inherited from SpecialistReport, and worth pinning here: it means a deck
    # can never present a claim whose page the reader has no way to reach.
    finding, _ = _finding()

    with pytest.raises(ValidationError):
        PitchDeck(
            findings=[finding],
            sources=[],
            confidence=0.5,
            idea_title="Hourly Coach Switch",
            slides=[Slide(name="Market", headline="grew")],
        )


def test_the_sources_of_both_specialists_reach_the_deck():
    model = FakeModel(_draft(DraftSlide(name="Market", headline="grew", finding_numbers=[1, 2])))

    result = Pitch(model=model).assemble(
        idea=_idea(),
        memory=MemorySlice(),
        research=_dossier(_finding("from research")),
        competition=_map(_finding("from competition")),
    )

    assert len(result.deck.sources) == 2


def test_a_source_both_specialists_fetched_is_listed_once():
    # Research and Competitor run separately, so each dedupes only within its
    # own gather. A live run had both fetch the same pricing page, and the deck
    # listed it twice — which in a numbered list reads as two sources agreeing,
    # the exact failure gather_many's content-hash dedup exists to prevent.
    finding, shared = _finding("both agents found this")
    dossier = ResearchDossier(
        findings=[finding],
        sources=[shared],
        confidence=0.6,
        market_size=MarketSize(low=1e6, high=4e6, uncertainty="unmeasured"),
        incumbents=[],
        why_now="now",
        risks=[],
    )
    competition = CompetitorMap(
        findings=[],
        sources=[shared],
        confidence=0.5,
        moat_assessment="nothing obvious",
    )
    model = FakeModel(_draft(DraftSlide(name="Market", headline="grew", finding_numbers=[1])))

    result = Pitch(model=model).assemble(
        idea=_idea(), memory=MemorySlice(), research=dossier, competition=competition
    )

    assert len(result.deck.sources) == 1


def test_deduping_sources_keeps_the_order_they_were_gathered_in():
    first, source_one = _finding("one")
    second, source_two = _finding("two")
    dossier = ResearchDossier(
        findings=[first],
        sources=[source_one],
        confidence=0.6,
        market_size=MarketSize(low=1e6, high=4e6, uncertainty="unmeasured"),
        incumbents=[],
        why_now="now",
        risks=[],
    )
    competition = CompetitorMap(
        findings=[second],
        sources=[source_one, source_two],
        confidence=0.5,
        moat_assessment="nothing obvious",
    )
    model = FakeModel(_draft(DraftSlide(name="Market", headline="grew")))

    result = Pitch(model=model).assemble(
        idea=_idea(), memory=MemorySlice(), research=dossier, competition=competition
    )

    assert [s.id for s in result.deck.sources] == [source_one.id, source_two.id]

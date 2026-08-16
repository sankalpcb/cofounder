import uuid
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from founder.agents.contracts import (
    WEEKLY_SIGNAL_CEILING,
    Citation,
    DerivationInput,
    Derivation,
    Finding,
    FoundersEdge,
    MarketSize,
    SignalDigest,
    SignalKind,
    Source,
    SurfacedSignal,
)

pytestmark = pytest.mark.tier1


def a_citation() -> Citation:
    return Citation(source_id=uuid.uuid4(), quote="the market grew 20% in 2025")


def test_a_finding_without_a_citation_is_rejected():
    # The core anti-hallucination constraint: an agent cannot assert anything
    # it cannot point at. See spec section 4.
    with pytest.raises(ValidationError):
        Finding(claim="the market is large", citations=[])


def test_a_finding_with_a_citation_is_accepted():
    finding = Finding(claim="the market is large", citations=[a_citation()])

    assert finding.citations[0].quote


def test_a_derivation_input_must_carry_its_own_citation():
    with pytest.raises(ValidationError):
        DerivationInput(name="clinics in US", value=200_000.0, citation=None)


def test_market_size_with_neither_derivation_nor_range_is_rejected():
    # A bare point estimate is the Market Research agent's named failure mode.
    with pytest.raises(ValidationError, match="derivation or a range"):
        MarketSize()


def test_market_size_accepts_a_sourced_range_when_inputs_cannot_be_found():
    size = MarketSize(low=1e8, high=4e8, uncertainty="no public data on clinic software spend")

    assert size.is_estimate_only


def test_market_size_accepts_a_fully_sourced_derivation():
    size = MarketSize(
        derivation=Derivation(
            inputs=[
                DerivationInput(name="clinics", value=200_000.0, citation=a_citation()),
                DerivationInput(name="annual spend", value=1_200.0, citation=a_citation()),
            ],
            formula="clinics * annual_spend",
            result=240_000_000.0,
        )
    )

    assert not size.is_estimate_only


def test_market_size_rejects_a_range_missing_its_uncertainty_statement():
    with pytest.raises(ValidationError):
        MarketSize(low=1e8, high=4e8)


def test_a_range_whose_bounds_are_equal_is_a_point_estimate_and_is_rejected():
    # Found by the tier-5 scenario for Market Research. The rule was written
    # as "a derivation or a range", and low == high satisfies the letter of
    # that while being exactly the thing it forbids: a single confident number
    # with a second copy of itself for cover.
    with pytest.raises(ValidationError, match="point estimate"):
        MarketSize(low=4.2e8, high=4.2e8, uncertainty="hard to say")


def test_a_range_running_backwards_is_rejected():
    with pytest.raises(ValidationError, match="point estimate|low"):
        MarketSize(low=4e8, high=1e8, uncertainty="hard to say")


def test_a_range_with_distinct_bounds_is_still_fine():
    assert MarketSize(low=1e8, high=4e8, uncertainty="no public data").is_estimate_only


# --------------------------------------------------------------------------
# Signal Scout — spec section 4.7. The failure mode is noise, and two of the
# four defences against it are things a type can refuse to express.
# --------------------------------------------------------------------------


def a_source() -> Source:
    return Source(
        id=uuid.uuid4(),
        url="https://example.com/rule-change",
        fetched_at=datetime(2026, 8, 16, tzinfo=timezone.utc),
    )


def a_signal(source: Source, *, summary: str = "the filing deadline moved to January") -> SurfacedSignal:
    return SurfacedSignal(
        kind=SignalKind.REGULATORY,
        summary=summary,
        why_now="the rule takes effect in ninety days",
        why_you=FoundersEdge(
            fact_id=uuid.uuid4(),
            fact_value="built compliance tooling for two dental groups",
            why="they have shipped exactly this filing before",
        ),
        citation=Citation(source_id=source.id, quote="the filing deadline moves to January"),
        fit_score=0.8,
    )


def test_a_surfaced_signal_without_a_pointer_at_a_founder_fact_is_rejected():
    # Spec section 4.7: every surfaced signal states why you, citing a
    # specific profile_facts.id. No fit justification, no surface — and the
    # cheapest way to enforce that is to make the alternative unbuildable.
    with pytest.raises(ValidationError):
        SurfacedSignal(
            kind=SignalKind.REGULATORY,
            summary="the filing deadline moved to January",
            why_now="the rule takes effect in ninety days",
            citation=a_citation(),
            fit_score=0.8,
        )


def test_a_digest_carrying_more_signals_than_the_weekly_ceiling_is_rejected():
    # The ceiling is the first defence against noise, and a ceiling that can be
    # exceeded by whatever the model felt strongly about is not one.
    source = a_source()
    too_many = [a_signal(source, summary=f"event {n}") for n in range(WEEKLY_SIGNAL_CEILING + 1)]

    with pytest.raises(ValidationError, match="ceiling"):
        SignalDigest(findings=[], sources=[source], confidence=0.5, signals=too_many)


def test_a_digest_with_no_signals_at_all_is_valid():
    # A silent week is a correct outcome, not an empty result to be apologised
    # for. Spec section 4.7.
    digest = SignalDigest(findings=[], sources=[], confidence=0.2)

    assert digest.signals == []


def test_a_signal_citing_a_source_the_digest_does_not_carry_is_rejected():
    with pytest.raises(ValidationError, match="citations reference ids"):
        SignalDigest(
            findings=[],
            sources=[a_source()],
            confidence=0.5,
            signals=[a_signal(a_source())],
        )

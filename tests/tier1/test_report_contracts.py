import uuid

import pytest
from pydantic import ValidationError

from founder.agents.contracts import (
    Citation,
    DerivationInput,
    Derivation,
    Finding,
    MarketSize,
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

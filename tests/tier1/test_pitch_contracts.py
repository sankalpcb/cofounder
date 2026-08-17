"""The types that keep an assumption from passing as a finding.

Each test here is a failure the deck could otherwise commit silently. An
assumption with no falsifier is a wish; a SAM with no SOM reads as the
obtainable market; a growth rate written as 14 instead of 0.14 is wrong by two
orders of magnitude and looks entirely reasonable on the page.
"""

import uuid

import pytest
from pydantic import ValidationError

from founder.agents.contracts import (
    Assumption,
    Citation,
    Finding,
    FundingEvent,
    GrowthRate,
    MarketNarrowing,
    MarketSize,
    Som,
)

pytestmark = pytest.mark.tier1


def _citation() -> Citation:
    return Citation(source_id=uuid.uuid4(), quote="the market grew 14% a year")


def _assumption() -> Assumption:
    return Assumption(
        claim="we take 2% of the serviceable market in year one",
        rests_on="one city, and the two turfs we already have access to",
        falsified_by="fewer than 40 paid bookings in the first quarter",
    )


def _sam() -> MarketSize:
    return MarketSize(low=1_000_000.0, high=4_000_000.0, uncertainty="nobody has measured it")


def test_an_assumption_needs_something_that_would_disprove_it():
    with pytest.raises(ValidationError):
        Assumption(claim="we will win", rests_on="belief", falsified_by="")


def test_an_assumption_needs_to_say_what_it_rests_on():
    with pytest.raises(ValidationError):
        Assumption(claim="we will win", rests_on="", falsified_by="losing")


def test_an_assumption_is_not_a_finding():
    assert not issubclass(Assumption, Finding)


def test_an_assumption_carries_no_citations_by_default():
    assert _assumption().basis == []


def test_an_assumption_may_name_the_benchmark_it_was_reasoned_from():
    assumption = Assumption(
        claim="a 12% take rate is achievable",
        rests_on="published marketplace take rates in adjacent categories",
        falsified_by="coaches refusing above 8% in the first ten conversations",
        basis=[_citation()],
    )

    assert len(assumption.basis) == 1


def test_a_som_cannot_exist_without_its_assumption():
    with pytest.raises(ValidationError):
        Som(value=1_000_000.0, share_of_sam=0.02)


def test_a_som_share_must_be_a_fraction():
    with pytest.raises(ValidationError):
        Som(value=1_000_000.0, share_of_sam=2.0, assumption=_assumption())


def test_a_som_share_cannot_be_zero():
    with pytest.raises(ValidationError):
        Som(value=1_000_000.0, share_of_sam=0.0, assumption=_assumption())


def test_a_som_value_cannot_be_zero():
    with pytest.raises(ValidationError):
        Som(value=0.0, share_of_sam=0.02, assumption=_assumption())


def test_a_narrowing_cannot_carry_a_sam_without_a_som():
    with pytest.raises(ValidationError):
        MarketNarrowing(sam=_sam())


def test_a_narrowing_holds_sam_som_and_optional_growth():
    narrowing = MarketNarrowing(
        sam=_sam(),
        som=Som(value=80_000.0, share_of_sam=0.02, assumption=_assumption()),
    )

    assert narrowing.growth is None


def test_a_growth_rate_carries_its_period_and_its_citation():
    growth = GrowthRate(cagr=0.14, period="2024-2030", citation=_citation())

    assert growth.cagr == 0.14
    assert growth.period == "2024-2030"


def test_a_growth_rate_needs_a_period():
    with pytest.raises(ValidationError):
        GrowthRate(cagr=0.14, period="", citation=_citation())


def test_a_funding_event_may_have_no_disclosed_amount():
    event = FundingEvent(company="Acme", round="Series A", citation=_citation())

    assert event.amount is None
    assert event.investors == []

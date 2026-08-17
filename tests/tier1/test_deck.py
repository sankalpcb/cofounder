"""The written deck, and the two things it must never let slide.

An assumption printed like a finding defeats every mechanism upstream of it at
the last possible moment. And the readiness line must survive into the file,
because the file is the artefact that gets shown to someone who was not here
when the run happened.
"""

import pytest

# Builders from the pitch tests. Same reasoning as everywhere else: a forked
# fixture drifts from the type it stands for.
from test_pitch import _assumption, _deck, _finding

from founder.agents.contracts import (
    MarketNarrowing,
    MarketSize,
    Slide,
    Som,
)
from founder.orchestrator.deck import pitch_markdown

pytestmark = pytest.mark.tier1


def test_the_readiness_line_is_in_the_written_file():
    finding, source = _finding()
    deck = _deck(
        Slide(name="Market", headline="grew", findings=[finding]),
        Slide(name="Ask", headline="raising", assumptions=[_assumption()]),
        sources=[source],
    )

    assert "1 of 2" in pitch_markdown(deck)


def test_the_readiness_line_comes_before_any_slide():
    deck = _deck(Slide(name="Ask", headline="raising", assumptions=[_assumption()]))
    written = pitch_markdown(deck)

    assert written.index("1 of 1") < written.index("## Ask")


def test_every_assumption_is_marked_as_one():
    deck = _deck(Slide(name="Ask", headline="raising", assumptions=[_assumption()]))
    written = pitch_markdown(deck)

    assert "Assumption" in written
    assert "we take 2% in year one" in written


def test_an_assumption_carries_what_would_disprove_it():
    deck = _deck(Slide(name="Ask", headline="raising", assumptions=[_assumption()]))

    assert "under 40 paid bookings in the first quarter" in pitch_markdown(deck)


def test_an_assumption_carries_what_it_rests_on():
    deck = _deck(Slide(name="Ask", headline="raising", assumptions=[_assumption()]))

    assert "two turfs we already reach" in pitch_markdown(deck)


def test_a_gap_says_the_founder_must_fill_it():
    deck = _deck(Slide(name="Team", headline="tbd", gaps=["who is building this"]))
    written = pitch_markdown(deck)

    assert "who is building this" in written
    assert "You must supply" in written


def test_a_finding_is_not_labelled_as_an_assumption():
    finding, source = _finding("the market grew")
    deck = _deck(
        Slide(name="Market", headline="grew", findings=[finding]), sources=[source]
    )
    written = pitch_markdown(deck)

    market_section = written.split("## Market", 1)[1].split("\n## ", 1)[0]
    assert "Assumption" not in market_section


def test_a_finding_carries_the_quote_it_rests_on():
    finding, source = _finding()
    deck = _deck(
        Slide(name="Market", headline="grew", findings=[finding]), sources=[source]
    )

    assert "grew 14% a year" in pitch_markdown(deck)


def test_every_slide_gets_a_heading():
    deck = _deck(
        Slide(name="Problem", headline="parents are stuck"),
        Slide(name="Solution", headline="book by the hour"),
    )
    written = pitch_markdown(deck)

    assert "## Problem" in written
    assert "## Solution" in written


def test_the_title_leads_the_document():
    deck = _deck(Slide(name="Problem", headline="parents are stuck"))

    assert pitch_markdown(deck).startswith("# Hourly Coach Switch")


def test_the_sizing_section_appears_when_there_is_a_narrowing():
    deck = _deck(Slide(name="Market", headline="grew"))
    deck.narrowing = MarketNarrowing(
        sam=MarketSize(low=1e6, high=4e6, uncertainty="unmeasured"),
        som=Som(value=80_000.0, share_of_sam=0.02, assumption=_assumption()),
    )
    written = pitch_markdown(deck)

    assert "## Market sizing" in written
    assert "80,000" in written
    assert "2% of SAM" in written


def test_the_som_assumption_is_marked_in_the_sizing_section():
    # The SOM is the number most likely to be read as research. It is not.
    deck = _deck(Slide(name="Market", headline="grew"))
    deck.narrowing = MarketNarrowing(
        sam=MarketSize(low=1e6, high=4e6, uncertainty="unmeasured"),
        som=Som(value=80_000.0, share_of_sam=0.02, assumption=_assumption()),
    )
    sizing = pitch_markdown(deck).split("## Market sizing", 1)[1].split("\n## ", 1)[0]

    assert "Assumption" in sizing


def test_no_sizing_section_without_a_narrowing():
    deck = _deck(Slide(name="Market", headline="unknown"))

    assert "## Market sizing" not in pitch_markdown(deck)


def test_the_document_ends_with_a_single_newline():
    deck = _deck(Slide(name="Problem", headline="parents are stuck"))
    written = pitch_markdown(deck)

    assert written.endswith("\n")
    assert not written.endswith("\n\n")


def test_the_headline_count_does_not_claim_assumptions_that_are_not_there():
    """A live run returned eleven headlines with no assumptions and no gaps.

    The count was right and the sentence was not: those slides did not rest on
    assumptions, they rested on nothing. Saying "rest on assumptions alone"
    about an empty slide overstates what the deck contains, which is the one
    direction this document must never err in.
    """
    deck = _deck(Slide(name="Team", headline="to write"))
    written = pitch_markdown(deck)

    assert "carry no verified evidence" in written
    assert "rest on assumptions alone" not in written

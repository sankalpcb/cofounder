"""Funding on the map, and what happens when it is invented.

The graveyard case is the one that earns the field. A company that raised
forty million and shut down anyway is the strongest available evidence about a
space — it says how much of this problem is capital — and until now no type
could hold it.
"""

import pytest

# Fakes from the competitor tests rather than rebuilt here. See the same note
# in test_market_narrowing.
from test_competitor import FakeModel, FakeSearch, a_draft, an_agent

from founder.agents.competitor import DraftFunding, competitor_queries
from founder.agents.sourcing import DraftCitation
from founder.agents.competitor import DraftCompetitor, DraftGraveyardEntry
from founder.memory.inmemory import InMemoryStore
from founder.tools.search import SearchResult

pytestmark = pytest.mark.tier1

BODY = (
    "Dentrix charges about $400 a month per practice. Betterdoc raised $40 million "
    "from Accel before shutting down in 2023 after failing to sign clinics at a "
    "price that covered its sales cost."
)


def _result() -> SearchResult:
    return SearchResult("https://example.com/a", "Dental competition", BODY)


def _run(draft):
    store = InMemoryStore()
    search = FakeSearch(_result())
    agent = an_agent(search, FakeModel(draft), store)
    return search, agent.map_competition(
        idea="dental booking software", founder_id=store.ensure_founder("me")
    )


def test_a_funding_query_joins_the_sweep():
    queries = competitor_queries("hourly coach marketplace", broaden=False)

    assert any("raised" in q.text for q in queries)


def test_the_funding_query_asks_for_recent_news():
    queries = competitor_queries("hourly coach marketplace", broaden=False)
    funding = next(q for q in queries if "raised" in q.text)

    assert funding.topic == "news"
    assert funding.time_range == "year"


def test_the_first_query_is_still_the_one_about_competitors():
    queries = competitor_queries("hourly coach marketplace", broaden=False)

    assert "competitors" in queries[0].text


def test_broadening_still_hunts_the_dead():
    queries = competitor_queries("hourly coach marketplace", broaden=True)

    assert any("shut down" in q.text or "pivoted" in q.text for q in queries)


def test_broadening_asks_a_different_first_question():
    plain = competitor_queries("dental booking", broaden=False)[0].text
    broadened = competitor_queries("dental booking", broaden=True)[0].text

    assert plain != broadened


def test_a_graveyard_entry_keeps_its_funding():
    draft = a_draft(
        competitors=[],
        graveyard=[
            DraftGraveyardEntry(
                name="Betterdoc",
                fate="shut down in 2023",
                citation=DraftCitation(source=1, quote="shutting down in 2023"),
                funding=DraftFunding(
                    company="Betterdoc",
                    amount=40_000_000.0,
                    round="Series B",
                    investors=["Accel"],
                    citation=DraftCitation(source=1, quote="raised $40 million"),
                ),
            )
        ],
    )

    _, result = _run(draft)

    assert result.map.graveyard[0].funding.amount == 40_000_000.0
    assert result.map.graveyard[0].funding.investors == ["Accel"]


def test_a_competitor_with_no_funding_is_unaffected():
    draft = a_draft(
        competitors=[
            DraftCompetitor(
                name="Dentrix",
                what_they_do="practice management",
                pricing="$400/mo",
                citation=DraftCitation(source=1, quote="charges about $400 a month"),
            )
        ],
        graveyard=[],
    )

    _, result = _run(draft)

    assert result.map.competitors[0].funding is None


def test_an_invented_funding_quote_drops_the_whole_competitor():
    # Not just the funding. A company whose sourced claim was invented is not a
    # company this run found, and keeping it minus the funding would present a
    # fabrication as a partial success.
    draft = a_draft(
        competitors=[
            DraftCompetitor(
                name="Ghostco",
                what_they_do="practice management",
                citation=DraftCitation(source=1, quote="charges about $400 a month"),
                funding=DraftFunding(
                    company="Ghostco",
                    amount=90_000_000.0,
                    citation=DraftCitation(source=1, quote="this sentence is in no page"),
                ),
            )
        ],
        graveyard=[],
    )

    _, result = _run(draft)

    assert result.map.competitors == []
    assert "Ghostco" in result.dropped_entries


def test_an_invented_funding_quote_drops_a_graveyard_entry_too():
    draft = a_draft(
        competitors=[],
        graveyard=[
            DraftGraveyardEntry(
                name="Ghostco",
                fate="shut down",
                citation=DraftCitation(source=1, quote="shutting down in 2023"),
                funding=DraftFunding(
                    company="Ghostco",
                    amount=90_000_000.0,
                    citation=DraftCitation(source=1, quote="this sentence is in no page"),
                ),
            )
        ],
    )

    _, result = _run(draft)

    assert result.map.graveyard == []
    assert "Ghostco" in result.dropped_entries


def test_the_schema_tells_the_model_funding_is_in_absolute_units():
    from founder.agents.competitor import DraftCompetitorMap

    schema = DraftCompetitorMap.model_json_schema()["$defs"]["DraftFunding"]

    assert "absolute" in schema["properties"]["amount"]["description"].lower()

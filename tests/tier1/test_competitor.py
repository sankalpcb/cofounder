import uuid

import pytest

from founder.agents.competitor import (
    CompetitorAgent,
    CompetitorResult,
    DraftCompetitor,
    DraftCompetitorMap,
    DraftGraveyardEntry,
    competitor_queries,
)
from founder.agents.contracts import CompetitorMap
from founder.agents.sourcing import DraftCitation, Extract
from founder.memory.store import InMemoryStore
from founder.models import Tier
from founder.tools.search import SearchResult
from fakes import whole_page

pytestmark = pytest.mark.tier1

BODY = (
    "Dentrix charges about $400 a month per practice. Betterdoc shut down in 2023 after "
    "failing to sign clinics at a price that covered its sales cost."
)


class FakeSearch:
    """Takes the parameters ``Query`` can carry, as the real tool now does.

    A fake accepting less than the real protocol would fail a recency-bounded
    search that Tavily handles, which makes the fake the thing under test.
    """

    def __init__(self, *results: SearchResult):
        self._results = list(results)
        self.queries: list[str] = []
        self.calls: list[dict] = []

    def search(self, query: str, *, max_results: int = 5, **params) -> list[SearchResult]:
        self.queries.append(query)
        self.calls.append({"query": query, "max_results": max_results, **params})
        return self._results


class FakeModel:
    """Two models in one: the cheap tier that reads, the strong one that maps.

    ``calls`` holds only the mapping calls, so tests written before the split
    read the way they did. A test that says nothing about mining gets a miner
    that keeps the whole page.
    """

    def __init__(self, draft: DraftCompetitorMap, *, extracts: list[Extract] | None = None):
        self._draft = draft
        self._extracts = list(extracts) if extracts is not None else None
        self.calls: list[dict] = []
        self.mining_calls: list[dict] = []

    def structured(self, **kwargs):
        if kwargs.get("schema") is Extract:
            self.mining_calls.append(kwargs)
            if self._extracts is not None:
                return self._extracts[len(self.mining_calls) - 1]
            return whole_page(kwargs["user"])
        self.calls.append(kwargs)
        return self._draft


def a_result(body: str = BODY) -> SearchResult:
    return SearchResult(url="https://example.com/market", title="Market", body=body)


def a_draft(
    *,
    competitors: list[DraftCompetitor] | None = None,
    graveyard: list[DraftGraveyardEntry] | None = None,
) -> DraftCompetitorMap:
    return DraftCompetitorMap(
        competitors=competitors
        if competitors is not None
        else [
            DraftCompetitor(
                name="Dentrix",
                what_they_do="practice management suite",
                pricing="$400/month",
                citation=DraftCitation(source=1, quote="Dentrix charges about $400 a month"),
            )
        ],
        graveyard=graveyard
        if graveyard is not None
        else [
            DraftGraveyardEntry(
                name="Betterdoc",
                fate="shut down in 2023, sales cost exceeded price",
                citation=DraftCitation(source=1, quote="Betterdoc shut down in 2023"),
            )
        ],
        pricing_bands=["$300-500/month for full suites"],
        positioning_gaps=["nothing priced under $100 for single-chair practices"],
        moat_assessment="nothing obvious; incumbents could bundle this in a quarter",
        confidence=0.6,
    )


def an_agent(search: FakeSearch, model: FakeModel, store: InMemoryStore | None = None):
    return CompetitorAgent(search=search, model=model, store=store or InMemoryStore())


NAVIGATION = "Home | Pricing | About | Careers | Contact us today"


def test_the_pages_are_read_on_the_cheap_tier_and_mapped_on_the_strong_one():
    model = FakeModel(a_draft())

    an_agent(FakeSearch(a_result()), model).map_competition(
        idea="dental booking", founder_id=uuid.uuid4()
    )

    assert [call["tier"] for call in model.mining_calls] == [Tier.CHEAP]
    assert [call["tier"] for call in model.calls] == [Tier.STRONG]


def test_the_strong_model_is_shown_what_was_mined_rather_than_the_whole_page():
    search = FakeSearch(a_result(body=f"{NAVIGATION} {BODY}"))
    model = FakeModel(a_draft(), extracts=[Extract(passages=[BODY])])

    an_agent(search, model).map_competition(idea="dental booking", founder_id=uuid.uuid4())

    prompt = model.calls[0]["user"]
    assert BODY in prompt
    assert NAVIGATION not in prompt


def test_a_pricing_quote_from_a_mined_passage_still_resolves_to_its_page():
    # Pricing is the field this agent is most tempted to invent, so the split
    # must not become the thing that launders an invented one.
    store = InMemoryStore()
    founder = store.ensure_founder("f")
    search = FakeSearch(a_result(body=f"{NAVIGATION} {BODY}"))
    model = FakeModel(a_draft(), extracts=[Extract(passages=[BODY])])

    result = an_agent(search, model, store).map_competition(
        idea="dental booking", founder_id=founder
    )

    assert result.map.competitors[0].pricing == "$400/month"
    assert result.dropped_entries == []


def test_a_broadened_second_pass_mines_for_the_broadened_question():
    # The re-dispatch exists because the first question came back empty. A
    # miner still reading for the first one would drop exactly the adjacent
    # and dead companies the second pass went looking for.
    model = FakeModel(a_draft())

    an_agent(FakeSearch(a_result()), model).map_competition(
        idea="dental booking", founder_id=uuid.uuid4(), broaden=True
    )

    assert "shut down or pivoted" in model.mining_calls[0]["user"]


def test_competitors_and_graveyard_entries_resolve_to_cached_sources():
    store = InMemoryStore()
    founder = store.ensure_founder("f")

    result = an_agent(FakeSearch(a_result()), FakeModel(a_draft()), store).map_competition(
        idea="dental booking", founder_id=founder
    )

    assert result.map.competitors[0].citation.source_id == result.map.sources[0].id
    assert result.map.graveyard[0].citation.source_id == result.map.sources[0].id


def test_an_entry_whose_quote_is_invented_is_dropped():
    draft = a_draft(
        competitors=[
            DraftCompetitor(
                name="Ghostware",
                what_they_do="does not exist",
                citation=DraftCitation(source=1, quote="Ghostware leads the market"),
            )
        ]
    )

    result = an_agent(FakeSearch(a_result()), FakeModel(draft)).map_competition(
        idea="dental booking", founder_id=uuid.uuid4()
    )

    assert result.map.competitors == []
    assert result.dropped_entries == ["Ghostware"]


def test_pricing_may_be_absent_rather_than_invented():
    draft = a_draft(
        competitors=[
            DraftCompetitor(
                name="Dentrix",
                what_they_do="practice management suite",
                citation=DraftCitation(source=1, quote="Dentrix charges about $400 a month"),
            )
        ]
    )

    result = an_agent(FakeSearch(a_result()), FakeModel(draft)).map_competition(
        idea="dental booking", founder_id=uuid.uuid4()
    )

    assert result.map.competitors[0].pricing is None


# -- the named failure mode: "no competitors found" -------------------------


def test_nothing_alive_and_nothing_dead_reports_itself_as_under_searched():
    # Spec section 4.3. Reporting an open field here would be the single most
    # misleading output this agent could produce.
    draft = a_draft(competitors=[], graveyard=[])

    result = an_agent(FakeSearch(a_result()), FakeModel(draft)).map_competition(
        idea="dental booking", founder_id=uuid.uuid4()
    )

    assert result.under_searched


def test_a_graveyard_alone_is_not_under_searched():
    # A space where everyone died is a finding, and a strong one.
    draft = a_draft(competitors=[])

    result = an_agent(FakeSearch(a_result()), FakeModel(draft)).map_competition(
        idea="dental booking", founder_id=uuid.uuid4()
    )

    assert not result.under_searched


def test_live_competitors_alone_are_not_under_searched():
    draft = a_draft(graveyard=[])

    result = an_agent(FakeSearch(a_result()), FakeModel(draft)).map_competition(
        idea="dental booking", founder_id=uuid.uuid4()
    )

    assert not result.under_searched


def test_an_entry_dropped_for_a_bad_quote_never_leaves_the_run_looking_complete():
    # The map is judged on what survived verification, not on what the model
    # claimed. Otherwise a fabricated competitor would mask an empty result.
    #
    # Which flag it raises changed after a live run: this is a reading failure,
    # not a search failure, and calling it under-searched sent the founder to
    # broaden a search that had already returned the right page. What must not
    # change is that the run is flagged at all.
    draft = a_draft(
        competitors=[
            DraftCompetitor(
                name="Ghostware",
                what_they_do="does not exist",
                citation=DraftCitation(source=1, quote="Ghostware leads the market"),
            )
        ],
        graveyard=[],
    )

    result = an_agent(FakeSearch(a_result()), FakeModel(draft)).map_competition(
        idea="dental booking", founder_id=uuid.uuid4()
    )

    assert not result.map.competitors, "a dropped entry must never count as a competitor"
    assert result.misread
    assert result.under_searched or result.misread, "an empty map is never reported as a map"


# -- re-dispatch asks a different question ----------------------------------


def test_the_broadened_query_differs_from_the_first_pass():
    # Repeating a query that already came back empty returns the same nothing.
    assert (
        competitor_queries("dental booking")[0].text
        != competitor_queries("dental booking", broaden=True)[0].text
    )


def test_broadening_is_visible_in_the_query_the_tool_receives():
    search = FakeSearch(a_result())

    an_agent(search, FakeModel(a_draft())).map_competition(
        idea="dental booking", founder_id=uuid.uuid4(), broaden=True
    )

    assert "shut down" in search.queries[0]


def test_the_schema_tells_the_model_why_the_graveyard_is_required():
    described = DraftCompetitorMap.model_json_schema()["properties"]["graveyard"]["description"]

    assert "search failed" in described


def test_a_map_emptied_by_dropped_entries_is_not_reported_as_under_searched():
    # Found by a live tier-5 run. The model was handed a page naming NexHealth,
    # Zocdoc and Simplifeye, and returned "Transit" and "Acme Corp" with quotes
    # that were in no source. The quote check dropped both, correctly, and the
    # map came out empty — at which point the system called it under-searched
    # and told the founder to broaden the search.
    #
    # The search was not the problem. It returned the right page. Broadening it
    # asks a different question of a tool that already answered correctly, and
    # the one thing that went wrong — the reading — is left to happen again.
    result = CompetitorResult(
        map=CompetitorMap(
            findings=[],
            sources=[],
            confidence=0.5,
            competitors=[],
            graveyard=[],
            moat_assessment="nothing obvious",
        ),
        dropped_entries=["Transit", "Acme Corp"],
    )

    assert not result.under_searched
    assert result.misread

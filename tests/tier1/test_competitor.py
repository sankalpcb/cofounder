import uuid

import pytest

from founder.agents.competitor import (
    CompetitorAgent,
    DraftCompetitor,
    DraftCompetitorMap,
    DraftGraveyardEntry,
    competitor_query,
)
from founder.agents.sourcing import DraftCitation
from founder.memory.store import InMemoryStore
from founder.tools.search import SearchResult

pytestmark = pytest.mark.tier1

BODY = (
    "Dentrix charges about $400 a month per practice. Betterdoc shut down in 2023 after "
    "failing to sign clinics at a price that covered its sales cost."
)


class FakeSearch:
    def __init__(self, *results: SearchResult):
        self._results = list(results)
        self.queries: list[str] = []

    def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        return self._results


class FakeModel:
    def __init__(self, draft: DraftCompetitorMap):
        self._draft = draft
        self.calls: list[dict] = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        return self._draft


def a_result() -> SearchResult:
    return SearchResult(url="https://example.com/market", title="Market", body=BODY)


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


def test_an_entry_dropped_for_a_bad_quote_can_leave_the_run_under_searched():
    # The map is judged on what survived verification, not on what the model
    # claimed. Otherwise two fabricated competitors would mask a failed search.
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

    assert result.under_searched


# -- re-dispatch asks a different question ----------------------------------


def test_the_broadened_query_differs_from_the_first_pass():
    # Repeating a query that already came back empty returns the same nothing.
    assert competitor_query("dental booking") != competitor_query("dental booking", broaden=True)


def test_broadening_is_visible_in_the_query_the_tool_receives():
    search = FakeSearch(a_result())

    an_agent(search, FakeModel(a_draft())).map_competition(
        idea="dental booking", founder_id=uuid.uuid4(), broaden=True
    )

    assert "shut down" in search.queries[0]


def test_the_schema_tells_the_model_why_the_graveyard_is_required():
    described = DraftCompetitorMap.model_json_schema()["properties"]["graveyard"]["description"]

    assert "search failed" in described

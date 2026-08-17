"""Several questions, one numbered source list.

The dedup is the part that matters. Overlapping queries routinely return the
same page, and a page listed twice would be cited as two independent
corroborations of itself — the worst available failure of a scheme whose whole
premise is that a source number means a distinct source.
"""

import pytest

from founder.agents.sourcing import Query, SourcingError, gather, gather_many
from founder.memory.inmemory import InMemoryStore
from founder.tools.search import SearchResult

pytestmark = pytest.mark.tier1


class ScriptedSearch:
    """Answers each query from a script, and records how it was asked."""

    def __init__(self, by_query: dict[str, list[SearchResult]]):
        self._by_query = by_query
        self.calls: list[dict] = []

    def search(self, query: str, *, max_results: int = 5, **params) -> list[SearchResult]:
        self.calls.append({"query": query, "max_results": max_results, **params})
        return self._by_query.get(query, [])


def _founder(store):
    return store.ensure_founder("me")


def test_two_queries_return_one_numbered_list():
    store = InMemoryStore()
    search = ScriptedSearch(
        {
            "size": [SearchResult("a", "A", "body a")],
            "growth": [SearchResult("b", "B", "body b")],
        }
    )

    sources, bodies = gather_many(
        search=search,
        store=store,
        queries=[Query("size"), Query("growth")],
        founder_id=_founder(store),
        max_results=5,
    )

    assert [s.url for s in sources] == ["a", "b"]
    assert set(bodies.values()) == {"body a", "body b"}


def test_the_same_page_from_two_queries_is_one_source():
    store = InMemoryStore()
    same = SearchResult("a", "A", "identical body")
    search = ScriptedSearch({"size": [same], "growth": [same]})

    sources, _ = gather_many(
        search=search,
        store=store,
        queries=[Query("size"), Query("growth")],
        founder_id=_founder(store),
        max_results=5,
    )

    assert len(sources) == 1


def test_dedup_ignores_whitespace_the_way_content_hash_does():
    store = InMemoryStore()
    search = ScriptedSearch(
        {
            "size": [SearchResult("a", "A", "identical body")],
            "growth": [SearchResult("a-mirror", "A", "  identical body  ")],
        }
    )

    sources, _ = gather_many(
        search=search,
        store=store,
        queries=[Query("size"), Query("growth")],
        founder_id=_founder(store),
        max_results=5,
    )

    assert len(sources) == 1


def test_parameters_travel_with_their_own_query():
    store = InMemoryStore()
    search = ScriptedSearch({"funding": [SearchResult("a", "A", "body")]})

    gather_many(
        search=search,
        store=store,
        queries=[Query("funding", topic="news", time_range="year")],
        founder_id=_founder(store),
        max_results=5,
    )

    assert search.calls[0] == {
        "query": "funding",
        "max_results": 5,
        "topic": "news",
        "time_range": "year",
    }


def test_a_query_with_no_parameters_is_called_the_old_way():
    store = InMemoryStore()
    search = ScriptedSearch({"plain": [SearchResult("a", "A", "body")]})

    gather_many(
        search=search,
        store=store,
        queries=[Query("plain")],
        founder_id=_founder(store),
        max_results=5,
    )

    assert search.calls[0] == {"query": "plain", "max_results": 5}


def test_nothing_found_by_any_query_still_raises():
    store = InMemoryStore()
    search = ScriptedSearch({})

    with pytest.raises(SourcingError):
        gather_many(
            search=search,
            store=store,
            queries=[Query("nothing"), Query("also nothing")],
            founder_id=_founder(store),
            max_results=5,
        )


def test_one_query_finding_nothing_is_survivable():
    store = InMemoryStore()
    search = ScriptedSearch({"good": [SearchResult("a", "A", "body")]})

    sources, _ = gather_many(
        search=search,
        store=store,
        queries=[Query("good"), Query("empty")],
        founder_id=_founder(store),
        max_results=5,
    )

    assert len(sources) == 1


def test_gather_still_works_for_one_query():
    store = InMemoryStore()
    search = ScriptedSearch({"topic": [SearchResult("a", "A", "body")]})

    sources, _ = gather(
        search=search, store=store, query="topic", founder_id=_founder(store), max_results=5
    )

    assert len(sources) == 1
    assert search.calls[0] == {"query": "topic", "max_results": 5}


def test_gather_still_raises_when_a_search_returns_nothing():
    store = InMemoryStore()

    with pytest.raises(SourcingError):
        gather(
            search=ScriptedSearch({}),
            store=store,
            query="nothing",
            founder_id=_founder(store),
            max_results=5,
        )

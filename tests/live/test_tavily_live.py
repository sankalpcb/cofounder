"""Live check that the search tool works against the real Tavily API.

Excluded from default runs. Run explicitly with: uv run pytest -m live
"""

import os

import pytest

from founder.tools.search import RequestsTransport, TavilySearch

pytestmark = pytest.mark.live


@pytest.fixture
def tavily() -> TavilySearch:
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        pytest.skip("TAVILY_API_KEY not set")
    return TavilySearch(api_key=key, transport=RequestsTransport())


def test_live_search_returns_citable_sources(tavily: TavilySearch):
    results = tavily.search("dental practice management software market size", max_results=3)

    assert results, "expected at least one result"
    for result in results:
        assert result.url.startswith("http")
        # Every result must carry text, or it cannot support a citation.
        assert result.body.strip()
        assert result.content_hash


def test_live_search_bodies_are_substantial_enough_to_quote(tavily: TavilySearch):
    # Tavily returns extracted content rather than snippets. If this regresses
    # to link-only results, the whole citation model needs a fetch step.
    results = tavily.search("dental practice management software market size", max_results=3)

    assert max(len(r.body) for r in results) > 300

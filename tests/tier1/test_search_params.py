"""The search tool's request, and the dates it brings back.

Two things are being pinned. A parameter nobody set must not appear in the
payload at all — Tavily treats an explicit null differently from an absent
key, and every existing caller passes none of them. And a published date must
survive parsing in the two formats Tavily actually returns, without a
malformed one taking the whole result down with it.
"""

from datetime import date

import pytest

from founder.tools.search import TavilySearch, parse_tavily_response

pytestmark = pytest.mark.tier1


class FakeTransport:
    def __init__(self, payload: dict | None = None):
        self.payload = payload or {"results": []}
        self.sent: dict = {}

    def post(self, url: str, json: dict, headers: dict) -> dict:
        self.sent = json
        return self.payload


def test_unset_parameters_are_absent_from_the_payload():
    transport = FakeTransport()
    TavilySearch("k", transport).search("dental software", max_results=3)

    assert transport.sent == {"query": "dental software", "max_results": 3}


def test_set_parameters_reach_the_payload():
    transport = FakeTransport()
    TavilySearch("k", transport).search(
        "seed round",
        max_results=5,
        time_range="year",
        topic="news",
        search_depth="advanced",
        include_domains=["techcrunch.com"],
    )

    assert transport.sent["time_range"] == "year"
    assert transport.sent["topic"] == "news"
    assert transport.sent["search_depth"] == "advanced"
    assert transport.sent["include_domains"] == ["techcrunch.com"]


def test_published_date_is_parsed_from_rfc_1123():
    results = parse_tavily_response(
        {
            "results": [
                {
                    "url": "u",
                    "content": "body",
                    "published_date": "Mon, 10 Feb 2025 00:00:00 GMT",
                }
            ]
        }
    )

    assert results[0].published_date == date(2025, 2, 10)


def test_published_date_is_parsed_from_iso():
    results = parse_tavily_response(
        {"results": [{"url": "u", "content": "body", "published_date": "2025-02-10"}]}
    )

    assert results[0].published_date == date(2025, 2, 10)


def test_an_unparseable_date_costs_the_date_and_not_the_result():
    results = parse_tavily_response(
        {"results": [{"url": "u", "content": "body", "published_date": "last tuesday"}]}
    )

    assert len(results) == 1
    assert results[0].published_date is None


def test_a_result_with_no_date_field_is_unaffected():
    results = parse_tavily_response({"results": [{"url": "u", "content": "body"}]})

    assert results[0].published_date is None

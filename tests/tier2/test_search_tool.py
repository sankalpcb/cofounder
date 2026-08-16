import pytest

from founder.tools.search import TavilySearch, content_hash, parse_tavily_response

pytestmark = pytest.mark.tier2


def tavily_payload(*results: dict) -> dict:
    return {"query": "dental clinic software", "results": list(results)}


def a_result(url: str = "https://example.com/a", content: str = "Clinics spend $1200/yr.") -> dict:
    return {"title": "Dental IT spend", "url": url, "content": content, "score": 0.9}


class FakeTransport:
    """Stands in for the HTTP layer. Records what it was asked for."""

    def __init__(self, payload: dict):
        self.payload = payload
        self.calls: list[dict] = []

    def post(self, url: str, json: dict, headers: dict) -> dict:
        self.calls.append({"url": url, "json": json, "headers": headers})
        return self.payload


def test_parsing_turns_each_result_into_a_search_result():
    results = parse_tavily_response(tavily_payload(a_result()))

    assert len(results) == 1
    assert results[0].url == "https://example.com/a"
    assert results[0].title == "Dental IT spend"
    assert results[0].body == "Clinics spend $1200/yr."


def test_results_with_no_extractable_content_are_dropped():
    # A source with no text cannot support a citation, so it is worse than
    # useless downstream: it looks like evidence and isn't.
    results = parse_tavily_response(
        tavily_payload(a_result(content=""), a_result(url="https://example.com/b"))
    )

    assert [r.url for r in results] == ["https://example.com/b"]


def test_content_hash_is_stable_for_the_same_body():
    assert content_hash("Clinics spend $1200/yr.") == content_hash("Clinics spend $1200/yr.")


def test_content_hash_ignores_surrounding_whitespace():
    assert content_hash("  spend data\n") == content_hash("spend data")


def test_content_hash_differs_for_different_bodies():
    assert content_hash("spend data") != content_hash("revenue data")


def test_search_sends_the_query_and_returns_parsed_results():
    transport = FakeTransport(tavily_payload(a_result()))

    results = TavilySearch(api_key="k", transport=transport).search("dental software", max_results=3)

    assert transport.calls[0]["json"]["query"] == "dental software"
    assert transport.calls[0]["json"]["max_results"] == 3
    assert results[0].body == "Clinics spend $1200/yr."


def test_search_authenticates_with_a_bearer_header():
    transport = FakeTransport(tavily_payload(a_result()))

    TavilySearch(api_key="secret-key", transport=transport).search("q")

    assert transport.calls[0]["headers"]["Authorization"] == "Bearer secret-key"


def test_search_keeps_the_key_out_of_the_request_body():
    # Body auth still works but is legacy. Keeping the key in the header only
    # means it never lands in a logged or cached request payload.
    transport = FakeTransport(tavily_payload(a_result()))

    TavilySearch(api_key="secret-key", transport=transport).search("q")

    assert "api_key" not in transport.calls[0]["json"]


# -- what a search says about itself ------------------------------------------


def test_a_search_is_traced_as_a_step(tracer):
    # Spec section 8 names the tool layer as the likeliest source of trouble.
    # A trace that showed only model calls would be blind to exactly that.
    transport = FakeTransport(tavily_payload(a_result()))

    TavilySearch(api_key="k", transport=transport, tracer=tracer).search("dental software")

    assert tracer.names() == ["tavily search"]


def test_the_traced_search_records_the_query_and_how_much_came_back(tracer):
    transport = FakeTransport(tavily_payload(a_result(), a_result(url="https://example.com/b")))

    TavilySearch(api_key="k", transport=transport, tracer=tracer).search("dental software")

    observation = tracer.observations[0]
    assert observation.input == {"query": "dental software", "max_results": 5}
    assert observation.output == {"results": 2}


def test_the_api_key_never_reaches_the_trace(tracer):
    # Traces are stored, browsed and shared. A key that rides along in one has
    # been published to everyone with access to the stack.
    transport = FakeTransport(tavily_payload(a_result()))

    TavilySearch(api_key="secret-key", transport=transport, tracer=tracer).search("q")

    assert "secret-key" not in repr(tracer.observations)

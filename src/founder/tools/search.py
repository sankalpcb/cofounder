"""Web search via Tavily.

Tools are pure functions over data with no LLM involvement, so parsing is kept
separate from transport: the parser is tested for real, and the HTTP client is
injected rather than mocked.
"""

import hashlib
from dataclasses import dataclass
from typing import Protocol

from founder.telemetry import NullTracer, Tracer

TAVILY_SEARCH_URL = "https://api.tavily.com/search"


@dataclass(frozen=True)
class SearchResult:
    url: str
    title: str
    body: str

    @property
    def content_hash(self) -> str:
        return content_hash(self.body)


class Transport(Protocol):
    """The HTTP surface the search tool needs. Injected so tests use a fake."""

    def post(self, url: str, json: dict, headers: dict) -> dict: ...


def content_hash(body: str) -> str:
    """Stable digest of a page body, used as the source dedup key.

    Whitespace-insensitive so a re-fetch that differs only in formatting is
    recognised as the same source rather than stored twice.
    """
    return hashlib.sha256(body.strip().encode("utf-8")).hexdigest()


def parse_tavily_response(payload: dict) -> list[SearchResult]:
    """Convert a Tavily response into search results, dropping unusable ones.

    Results with no extractable text are discarded: a source with no body
    cannot support a citation, and keeping it would let something that looks
    like evidence flow downstream without being any.
    """
    results = []
    for raw in payload.get("results", []):
        body = (raw.get("content") or "").strip()
        if not body:
            continue
        results.append(
            SearchResult(
                url=raw["url"],
                title=raw.get("title", ""),
                body=body,
            )
        )
    return results


class RequestsTransport:
    """The real HTTP transport. Kept trivial so the logic worth testing is elsewhere."""

    def __init__(self, timeout: float = 30.0):
        self._timeout = timeout

    def post(self, url: str, json: dict, headers: dict) -> dict:
        import requests

        response = requests.post(url, json=json, headers=headers, timeout=self._timeout)
        response.raise_for_status()
        return response.json()


class TavilySearch:
    def __init__(self, api_key: str, transport: Transport, tracer: Tracer | None = None):
        self._api_key = api_key
        self._transport = transport
        self._tracer = tracer or NullTracer()

    def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        # The query and the count, never the headers. Spec section 8 names the
        # tool layer as the likeliest source of trouble, so it is worth seeing
        # in a trace — but a trace is stored, browsed and shared, and a key
        # that rides along in one has been published to everyone with access.
        with self._tracer.step(
            "tavily search", input={"query": query, "max_results": max_results}
        ) as step:
            payload = self._transport.post(
                TAVILY_SEARCH_URL,
                json={"query": query, "max_results": max_results},
                # Header auth, not the legacy body `api_key`: the key then never
                # lands in a logged or cached request payload.
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
            )
            results = parse_tavily_response(payload)
            step.update(output={"results": len(results)})
            return results

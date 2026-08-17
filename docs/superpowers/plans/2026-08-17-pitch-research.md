# Pitch Research Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give `founder` a `pitch` command that assembles investor-grade material for a kept idea, where every figure is either a verified citation or an explicitly falsifiable assumption.

**Architecture:** The three enablers land first — search parameters that can express recency, a multi-query `gather_many`, and an `Assumption` type. Then the missing figures go into the specialist that already owns each question (SAM/SOM/growth into Market Research, funding into Competitor). Finally a Pitch specialist composes their typed reports into slides; it does no sourcing of its own, so it can never mint a `Finding`.

**Tech Stack:** Python 3.11+, Pydantic v2, Typer, pytest (tier markers), LiteLLM, Tavily, Postgres + pgvector.

**Spec:** `docs/superpowers/specs/2026-08-17-pitch-research-design.md`

## Global Constraints

- Every numeric field in a model-facing schema states its units. Money uses `ABSOLUTE_UNITS` from `sourcing.py` verbatim; `cagr` is a fraction (`0.14`, never `14`).
- Every quote reaching a founder is checked against cached page text with `groundedness.quote_is_supported`. No new code path may skip it.
- Models cite sources by **1-based index** into a numbered list, never by id. Never add a field that accepts a source id from a model.
- New parameters on `Search.search` must be optional and omitted from the call when `None` — existing fakes across `tests/tier1/` accept only `(query, *, max_results)` and must keep working.
- Tier 1 and tier 3 tests run with an empty environment and call no model and no network.
- New tests carry the module-level marker matching their directory: `pytestmark = pytest.mark.tier1`.
- Run the suite with `uv run pytest -m tier1` (substitute the tier).
- Commit messages: lowercase `feat:`/`fix:`/`test:` prefix is NOT this repo's convention — match the existing log, which uses a plain declarative sentence. End every commit with `Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>`.

---

### Task 1: Search parameters and published dates

Spec P3.1, P3.2. Without this, "current" is not expressible at the tool layer.

**Files:**
- Modify: `src/founder/tools/search.py`
- Test: `tests/tier1/test_search_params.py` (create)

**Interfaces:**
- Consumes: nothing.
- Produces: `SearchResult(url, title, body, published_date: date | None)`; `TavilySearch.search(query, *, max_results=5, time_range=None, topic=None, search_depth=None, include_domains=None)`; `parse_tavily_response(payload) -> list[SearchResult]`.

- [ ] **Step 1: Write the failing tests**

Create `tests/tier1/test_search_params.py`:

```python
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
        {"results": [{"url": "u", "content": "body", "published_date": "Mon, 10 Feb 2025 00:00:00 GMT"}]}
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/tier1/test_search_params.py -v`
Expected: FAIL — `TypeError: search() got an unexpected keyword argument 'time_range'`, and `AttributeError: 'SearchResult' object has no attribute 'published_date'`.

- [ ] **Step 3: Add `published_date` to `SearchResult` and parse it**

In `src/founder/tools/search.py`, add imports at the top:

```python
from datetime import date, datetime
from email.utils import parsedate_to_datetime
```

Add the field to `SearchResult` (after `body`, so the positional order existing constructions rely on is unchanged):

```python
@dataclass(frozen=True)
class SearchResult:
    url: str
    title: str
    body: str
    #: When the page says it was published, when it says so at all. Not used to
    #: filter — used to make staleness visible. A 2018 page can back a quote
    #: perfectly and still have no business supporting a claim about why now.
    published_date: date | None = None
```

Add the parser above `parse_tavily_response`:

```python
def _parse_published(raw: str | None) -> date | None:
    """Read Tavily's published date, in either form it arrives in.

    Returns None rather than raising on anything else. A date is a nicety on
    top of a source; a malformed one must not cost the source itself, which is
    still perfectly able to support a quote.
    """
    if not raw:
        return None
    try:
        return parsedate_to_datetime(raw).date()
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
    except ValueError:
        return None
```

In `parse_tavily_response`, pass it through:

```python
        results.append(
            SearchResult(
                url=raw["url"],
                title=raw.get("title", ""),
                body=body,
                published_date=_parse_published(raw.get("published_date")),
            )
        )
```

- [ ] **Step 4: Add the search parameters**

Replace `TavilySearch.search` in `src/founder/tools/search.py`:

```python
    def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        time_range: str | None = None,
        topic: str | None = None,
        search_depth: str | None = None,
        include_domains: list[str] | None = None,
    ) -> list[SearchResult]:
        # Only what was asked for. An explicit null is not the same request as
        # an absent key, and every caller that predates these parameters sets
        # none of them — so the payload they produce must be byte-identical to
        # the one they produced before.
        payload: dict = {"query": query, "max_results": max_results}
        for name, value in (
            ("time_range", time_range),
            ("topic", topic),
            ("search_depth", search_depth),
            ("include_domains", include_domains),
        ):
            if value is not None:
                payload[name] = value

        # The query and what shapes it, never the headers. Spec section 8 names
        # the tool layer as the likeliest source of trouble, so it is worth
        # seeing in a trace — but a trace is stored, browsed and shared, and a
        # key that rides along in one has been published to everyone with access.
        with self._tracer.step("tavily search", input=payload) as step:
            response = self._transport.post(
                TAVILY_SEARCH_URL,
                json=payload,
                # Header auth, not the legacy body `api_key`: the key then never
                # lands in a logged or cached request payload.
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
            )
            results = parse_tavily_response(response)
            step.update(output={"results": len(results)})
            return results
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest tests/tier1/test_search_params.py -v`
Expected: 5 passed.

- [ ] **Step 6: Run the full tier-1 suite for regressions**

Run: `uv run pytest -m tier1`
Expected: all pass. If a test asserted on the tracer's `input` being `{"query": ..., "max_results": ...}`, it still holds — the payload for an unparameterised call is unchanged. If any test constructs `SearchResult` positionally with four arguments, it did not exist before this task; fix the call rather than the dataclass.

- [ ] **Step 7: Commit**

```bash
git add src/founder/tools/search.py tests/tier1/test_search_params.py
git commit -m "$(cat <<'EOF'
The search tool can finally ask for recent

It posted a query and a count and nothing else, so "current" was not a
thing any agent could request. Four optional parameters now reach Tavily,
and each is omitted entirely when unset — an explicit null is a different
request from an absent key, and every existing caller sets none of them.

Results carry a published date where the page states one. It filters
nothing. It exists so that a 2018 page backing a claim about why now is
visible as such, which no check the system had could previously see: the
quote really is in the page.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 2: `Query` and `gather_many`

Spec P3.3. A TAM needs different searches than a pain quote, and one `gather` cannot express that.

**Files:**
- Modify: `src/founder/agents/sourcing.py`
- Test: `tests/tier1/test_gather_many.py` (create)

**Interfaces:**
- Consumes: Task 1's `SearchResult` and search parameters.
- Produces: `sourcing.Query(text, time_range=None, topic=None, search_depth=None, include_domains=None)` with `.params() -> dict`; `sourcing.gather_many(*, search, store, queries, founder_id, max_results) -> tuple[list[Source], dict[uuid.UUID, str]]`. `gather` keeps its exact existing signature.

- [ ] **Step 1: Write the failing tests**

Create `tests/tier1/test_gather_many.py`:

```python
"""Several questions, one numbered source list.

The dedup is the part that matters. Overlapping queries routinely return the
same page, and a page listed twice would be cited as two independent
corroborations of itself — the worst available failure of a scheme whose whole
premise is that a source number means a distinct source.
"""

import pytest

from founder.agents.sourcing import Query, SourcingError, gather, gather_many
from founder.memory.store import InMemoryStore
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


def test_gather_still_works_and_still_raises_on_nothing():
    store = InMemoryStore()
    search = ScriptedSearch({"topic": [SearchResult("a", "A", "body")]})

    sources, _ = gather(
        search=search, store=store, query="topic", founder_id=_founder(store), max_results=5
    )
    assert len(sources) == 1
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/tier1/test_gather_many.py -v`
Expected: FAIL — `ImportError: cannot import name 'Query' from 'founder.agents.sourcing'`.

- [ ] **Step 3: Implement `Query` and `gather_many`**

In `src/founder/agents/sourcing.py`, add to the imports:

```python
from founder.tools.search import SearchResult, content_hash
```

Widen the `Search` protocol so a parameterised call type-checks:

```python
class Search(Protocol):
    def search(
        self, query: str, *, max_results: int = 5, **params
    ) -> list[SearchResult]: ...
```

Add the query type above `gather`:

```python
@dataclass(frozen=True)
class Query:
    """One question, and how the tool layer should be asked it.

    A dataclass rather than a bare string because the parameters belong to the
    question: a funding query wants recent news and a market-size query wants
    depth, and a call that carried one set for all of them would be asking the
    wrong question two times out of three.
    """

    text: str
    time_range: str | None = None
    topic: str | None = None
    search_depth: str | None = None
    include_domains: list[str] | None = None

    def params(self) -> dict:
        """Only what was set. See the payload comment in ``search.py``."""
        return {
            name: value
            for name, value in (
                ("time_range", self.time_range),
                ("topic", self.topic),
                ("search_depth", self.search_depth),
                ("include_domains", self.include_domains),
            )
            if value is not None
        }
```

Replace `gather` with `gather_many` plus a one-query `gather`:

```python
def gather_many(
    *,
    search: Search,
    store: Store,
    queries: Sequence[Query],
    founder_id: uuid.UUID,
    max_results: int,
) -> tuple[list[Source], dict[uuid.UUID, str]]:
    """Ask several questions, and return one numbered list of what came back.

    ``max_results`` is per query rather than per call: a run asking three
    questions should not have to divide a budget between them, and a market
    size starved of sources to satisfy a funding query is a worse answer for
    no saving anybody asked for.

    Deduped by content hash rather than by URL. The same report is routinely
    served from two addresses, and two entries for one page would let a model
    cite it twice and read as two sources agreeing.
    """
    sources: list[Source] = []
    bodies: dict[uuid.UUID, str] = {}
    seen: set[str] = set()

    for query in queries:
        for result in search.search(query.text, max_results=max_results, **query.params()):
            digest = result.content_hash
            if digest in seen:
                continue
            seen.add(digest)
            source = store.save_source(
                founder_id=founder_id, url=result.url, title=result.title, body=result.body
            )
            sources.append(source)
            bodies[source.id] = result.body

    if not sources:
        asked = ", ".join(repr(query.text) for query in queries)
        raise SourcingError(f"search returned no sources for {asked}")

    return sources, bodies


def gather(
    *,
    search: Search,
    store: Store,
    query: str,
    founder_id: uuid.UUID,
    max_results: int,
) -> tuple[list[Source], dict[uuid.UUID, str]]:
    """Search one query, then cache every result so its text can back a citation.

    Caching at gather time is what makes tier-3 a string comparison rather
    than a re-fetch: the page a claim rests on is still there months later,
    exactly as it read when the claim was made.

    A one-query call into ``gather_many`` rather than a parallel implementation
    — the dedup and the caching are the parts worth having exactly once.
    """
    return gather_many(
        search=search,
        store=store,
        queries=[Query(query)],
        founder_id=founder_id,
        max_results=max_results,
    )
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/tier1/test_gather_many.py -v`
Expected: 8 passed.

- [ ] **Step 5: Run the full tier-1 suite**

Run: `uv run pytest -m tier1`
Expected: all pass. `gather`'s signature, behaviour, and error message shape are unchanged for a single query.

- [ ] **Step 6: Commit**

```bash
git add src/founder/agents/sourcing.py tests/tier1/test_gather_many.py
git commit -m "$(cat <<'EOF'
One run, several questions, still one numbered list

Every sourced specialist asked exactly one question, because gather took
exactly one query. A market size and the funding that would date it are
not the same search, and the agent had no way to say so.

gather_many takes a Query per question, carrying the parameters that
question needs. Results dedupe by content hash, not URL: the same report
is served from two addresses often enough, and two entries for one page
would let a model cite it twice and read as two sources agreeing.

gather is now a one-query call into it, so the caching that makes tier 3
a string comparison lives in one place.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 3: The contracts

Spec P4. `Assumption` is the type that makes the fundable-looking deck inexpressible.

**Files:**
- Modify: `src/founder/agents/contracts.py`
- Test: `tests/tier1/test_pitch_contracts.py` (create)

**Interfaces:**
- Consumes: existing `Citation`, `MarketSize`.
- Produces: `Assumption(claim, rests_on, falsified_by, basis=[])`; `GrowthRate(cagr, period, citation)`; `Som(value, share_of_sam, assumption)`; `MarketNarrowing(sam, som, growth=None)`; `FundingEvent(company, amount=None, round=None, announced=None, investors=[], citation)`.

- [ ] **Step 1: Write the failing tests**

Create `tests/tier1/test_pitch_contracts.py`:

```python
"""The types that keep an assumption from passing as a finding.

Each test here is a failure the deck could otherwise commit silently. An
assumption with no falsifier is a wish; a SAM with no SOM reads as the
obtainable market; a growth rate written as 14 instead of 0.14 is wrong by two
orders of magnitude and looks entirely reasonable.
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
        Som(value=0.0, share_of_sam=0.0, assumption=_assumption())


def test_a_narrowing_cannot_carry_a_sam_without_a_som():
    with pytest.raises(ValidationError):
        MarketNarrowing(sam=MarketSize(low=1.0, high=2.0, uncertainty="wide"))


def test_a_narrowing_holds_sam_som_and_optional_growth():
    narrowing = MarketNarrowing(
        sam=MarketSize(low=1.0, high=2.0, uncertainty="wide"),
        som=Som(value=1.0, share_of_sam=0.02, assumption=_assumption()),
    )

    assert narrowing.growth is None


def test_a_growth_rate_carries_its_period_and_its_citation():
    growth = GrowthRate(cagr=0.14, period="2024-2030", citation=_citation())

    assert growth.cagr == 0.14
    assert growth.period == "2024-2030"


def test_a_funding_event_may_have_no_disclosed_amount():
    event = FundingEvent(company="Acme", round="Series A", citation=_citation())

    assert event.amount is None
    assert event.investors == []
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/tier1/test_pitch_contracts.py -v`
Expected: FAIL — `ImportError: cannot import name 'Assumption' from 'founder.agents.contracts'`.

- [ ] **Step 3: Add the contracts**

In `src/founder/agents/contracts.py`, confirm `date` is imported (`from datetime import date, datetime`; add `date` if only `datetime` is there). Add after the `MarketSize` definition:

```python
class Assumption(BaseModel):
    """A claim no source can support, made visible as exactly that.

    Not a ``Finding`` and with no path to becoming one. That is the type doing
    the work, in the same way ``IdeaProposal.why_this_founder`` pointing at a
    real ``profile_facts`` row is what makes generic slop structurally
    inexpressible rather than merely discouraged.

    ``falsified_by`` is required because an assumption nobody can disprove is
    not an assumption, it is a wish — and a deck full of wishes reads exactly
    like a deck full of research, which is the failure this type exists for.
    """

    claim: str = Field(min_length=1)
    rests_on: str = Field(min_length=1, description="what this takes to be true")
    falsified_by: str = Field(min_length=1, description="what observation would kill it")
    #: Sourced benchmarks this was extrapolated *from* — a published take rate
    #: that an assumed take rate was reasoned from. Never promotes the
    #: assumption to a finding; an extrapolation is not an observation.
    basis: list[Citation] = Field(default_factory=list)


class GrowthRate(BaseModel):
    """How fast the market is growing, and over what window."""

    #: A fraction: 0.14 for 14%. Stated here for the reason ABSOLUTE_UNITS
    #: exists — a model copying "14%" into a float is wrong by two orders of
    #: magnitude and produces a number that looks entirely reasonable.
    cagr: float
    period: str = Field(min_length=1, description="the window, as in '2024-2030'")
    citation: Citation


class Som(BaseModel):
    """The obtainable market, carried with the assumption that produced it.

    Deliberately not a ``MarketSize``. A founder's share in year one has no
    page to quote, and typing it as a market size would invite a derivation
    whose inputs cannot be cited — which is the failure ``research._market_size``
    raises on today. The figure cannot be constructed without the reasoning
    that would falsify it.
    """

    value: float = Field(gt=0.0, description=f"the obtainable market in {_ABSOLUTE_UNITS_NOTE}")
    share_of_sam: float = Field(gt=0.0, le=1.0, description="a fraction of the SAM")
    assumption: Assumption


class MarketNarrowing(BaseModel):
    """SAM and SOM, which only mean anything together.

    A wrapper rather than flat fields on the dossier so that a SAM cannot
    arrive without a SOM. A SAM alone reads as the obtainable market, and is
    the single most misleading figure a deck can carry.
    """

    sam: MarketSize
    som: Som
    growth: GrowthRate | None = None


class FundingEvent(BaseModel):
    """Money a company raised, as a source states it.

    ``amount`` is optional for the reason ``Competitor.pricing`` is: a stated
    round with no disclosed figure is a real and common fact, and an invented
    figure is worse than an admitted gap.
    """

    company: str = Field(min_length=1)
    amount: float | None = None
    round: str | None = Field(default=None, description="as in 'Series A'")
    announced: date | None = None
    investors: list[str] = Field(default_factory=list)
    citation: Citation
```

Define the units note near the top of the module, beside the other shared text:

```python
#: Mirrors ``sourcing.ABSOLUTE_UNITS``, restated here because contracts must
#: not import from sourcing — sourcing imports from contracts.
_ABSOLUTE_UNITS_NOTE = "absolute units, never abbreviated"
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `uv run pytest tests/tier1/test_pitch_contracts.py -v`
Expected: 12 passed.

- [ ] **Step 5: Run the full tier-1 suite**

Run: `uv run pytest -m tier1`
Expected: all pass. Nothing existing is modified; these are additions.

- [ ] **Step 6: Commit**

```bash
git add src/founder/agents/contracts.py tests/tier1/test_pitch_contracts.py
git commit -m "$(cat <<'EOF'
A claim with no source, that cannot be mistaken for one

Assumption is not a Finding and has no path to becoming one, which is the
whole of its job. It requires what it rests on and what would disprove it,
because an assumption nobody can disprove is a wish, and a deck of wishes
reads exactly like a deck of research.

SOM is deliberately not a MarketSize. A founder's year-one share has no
page to quote, and typing it as one would invite a derivation whose inputs
cannot be cited. It carries its assumption inseparably instead.

MarketNarrowing wraps SAM with SOM so a SAM cannot arrive alone. Alone, it
reads as the obtainable market, which is the most misleading figure a deck
can carry.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 4: The `market` fact

Spec P6. Without a market boundary there is no honest SAM, and every agent currently searches globally by accident.

**Files:**
- Modify: `src/founder/memory/records.py`
- Modify: `src/founder/agents/onboarding.py`
- Create: `migrations/004_market_fact.sql`
- Test: `tests/tier1/test_onboarding.py` (modify — add cases)

**Interfaces:**
- Consumes: nothing.
- Produces: `FactKind.MARKET`; a sixth entry in `OPENING_QUESTIONS`.

- [ ] **Step 1: Read the existing glossary before touching it**

Run: `uv run python -c "from founder.memory.records import FactKind; print(list(FactKind))"` and read `src/founder/memory/records.py:41-90` — the enum has a glossary dict beside it explaining what each kind means in the words a model is given. The new kind needs an entry there or classification will drift; `records.py:58` explains why.

- [ ] **Step 2: Write the failing tests**

Append to `tests/tier1/test_onboarding.py`:

```python
def test_market_is_one_of_the_things_worth_knowing():
    assert FactKind.MARKET.value == "market"


def test_every_fact_kind_has_a_glossary_entry():
    from founder.memory.records import FACT_GLOSSARY

    assert set(FACT_GLOSSARY) == set(FactKind)


def test_the_interview_asks_which_market():
    kinds = [kind for kind, _ in OPENING_QUESTIONS]

    assert FactKind.MARKET in kinds


def test_the_market_question_permits_having_no_geography():
    question = next(text for kind, text in OPENING_QUESTIONS if kind is FactKind.MARKET)

    assert "if it does not" in question
```

Ensure the module imports `FactKind` and `OPENING_QUESTIONS` — it already imports `OPENING_QUESTIONS`; add `FactKind` to the `founder.memory.records` import if absent.

- [ ] **Step 3: Run the tests to verify they fail**

Run: `uv run pytest tests/tier1/test_onboarding.py -v -k "market or glossary"`
Expected: FAIL — `AttributeError: MARKET`.

- [ ] **Step 4: Add the enum member and its glossary entry**

In `src/founder/memory/records.py`, add to `FactKind` after `LINK`:

```python
    MARKET = "market"
```

Add the matching glossary entry (match the surrounding dict's exact key style and phrasing register):

```python
    FactKind.MARKET: (
        "which market they sell into — a country, a city, a segment. What "
        "bounds the addressable market, not where they happen to live"
    ),
```

- [ ] **Step 5: Add the opening question**

In `src/founder/agents/onboarding.py`, add to `OPENING_QUESTIONS` after the `CAPITAL` entry:

```python
    (
        FactKind.MARKET,
        "Which market are you selling into, and how far can you physically reach? "
        "Name the country or city if that matters, and say if it does not.",
    ),
```

The trailing clause is load-bearing. A founder building something global will otherwise invent a geography to satisfy the question, and a wrong `market` fact is worse than an absent one — it narrows every SAM the system will ever compute for them.

- [ ] **Step 6: Write the migration**

Create `migrations/004_market_fact.sql`:

```sql
-- The market fact. profile_facts.kind is stored as text with no enum
-- constraint, so this adds no column and alters no type: it exists so the
-- checkout that introduced the kind is recorded where every other schema fact
-- is recorded, rather than being visible only in Python.
--
-- Nothing to backfill. A founder interviewed before this migration has no
-- market fact, and the agents that want one already treat its absence as a
-- question to ask rather than a value to invent.
SELECT 1;
```

- [ ] **Step 7: Run the tests to verify they pass**

Run: `uv run pytest tests/tier1/test_onboarding.py -v`
Expected: all pass, including the four new cases.

- [ ] **Step 8: Run the full tier-1 suite**

Run: `uv run pytest -m tier1`
Expected: all pass. Watch for tests asserting on the *number* of opening questions or on `max_questions` defaults — `cli.py:277` defaults `--max-questions`, and a test pinning five openers now needs six.

- [ ] **Step 9: Commit**

```bash
git add src/founder/memory/records.py src/founder/agents/onboarding.py migrations/004_market_fact.sql tests/tier1/test_onboarding.py
git commit -m "$(cat <<'EOF'
Which market, asked once, for every agent that needed it

Nothing ever asked where the founder sells. A run about hourly coaching in
Bangalore came back with US labour statistics, and the only reason it knew
about Bangalore at all was a model inferring it from a university named in
a network fact.

The sixth opening question ends with "and say if it does not", which is
load-bearing: a founder building something global will otherwise invent a
geography to satisfy the question, and a wrong market fact is worse than an
absent one — it narrows every SAM the system will ever compute for them.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 5: Market Research narrowing

Spec P5.1. SAM, SOM and growth go into the specialist that already owns market size.

**Files:**
- Modify: `src/founder/agents/research.py`
- Modify: `src/founder/agents/contracts.py` (one field on `ResearchDossier`)
- Test: `tests/tier1/test_market_narrowing.py` (create)

**Interfaces:**
- Consumes: Task 2's `Query`/`gather_many`, Task 3's `MarketNarrowing`/`Som`/`GrowthRate`/`Assumption`, Task 4's `FactKind.MARKET`.
- Produces: `ResearchDossier.narrowing: MarketNarrowing | None`; `research.market_queries(topic, market) -> list[Query]`; `DraftDossier.narrowing: DraftNarrowing | None`.

- [ ] **Step 1: Write the failing tests**

Create `tests/tier1/test_market_narrowing.py`:

```python
"""SAM only means something inside a stated market.

The behaviour worth pinning is the refusal: with no market fact there is no
serviceable available market to report, and a run that invented one from a
global figure would be producing the deck's most misleading number on its own
initiative.
"""

import uuid

import pytest

from founder.agents.contracts import MarketNarrowing
from founder.agents.research import market_queries
from founder.memory.records import FactKind, ProfileFact
from founder.memory.slice import MemorySlice

pytestmark = pytest.mark.tier1


def _fact(kind: FactKind, value: str) -> ProfileFact:
    return ProfileFact(
        id=uuid.uuid4(), kind=kind, value=value, source="interview", confidence=0.9
    )


def test_a_market_fact_produces_a_sized_and_a_growth_query():
    queries = market_queries("hourly sports coaching", market="Bangalore, India")

    assert len(queries) == 3
    assert any("market size" in q.text and "Bangalore, India" in q.text for q in queries)
    assert any("CAGR" in q.text or "growth" in q.text for q in queries)


def test_the_size_query_asks_for_depth():
    queries = market_queries("hourly sports coaching", market="India")
    sizing = next(q for q in queries if "market size" in q.text)

    assert sizing.search_depth == "advanced"


def test_the_growth_query_is_bounded_to_recent_years():
    queries = market_queries("hourly sports coaching", market="India")
    growth = next(q for q in queries if "growth" in q.text or "CAGR" in q.text)

    assert growth.time_range == "year"


def test_without_a_market_there_is_no_sizing_query():
    queries = market_queries("hourly sports coaching", market=None)

    assert len(queries) == 1
    assert queries[0].text == "hourly sports coaching"


def test_narrowing_is_optional_on_the_dossier():
    from founder.agents.contracts import ResearchDossier

    assert ResearchDossier.model_fields["narrowing"].default is None
    assert MarketNarrowing is not None
```

Add to the same file a test of the agent's refusal, following the `FakeSearch`/`FakeModel` pattern in `tests/tier1/test_market_research.py` (read that file first and copy its fakes rather than inventing new ones — the `FakeModel` there already answers both the mining and synthesis calls):

```python
def test_a_run_without_a_market_fact_reports_the_gap_and_no_sam():
    """Copy the FakeSearch/FakeModel setup from tests/tier1/test_market_research.py.

    Script a DraftDossier whose `narrowing` is None, run MarketResearch with a
    MemorySlice carrying a SKILL fact and no MARKET fact, and assert:
        assert result.dossier.narrowing is None
        assert any("market" in q.lower() for q in result.dossier.open_questions)
    """
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/tier1/test_market_narrowing.py -v`
Expected: FAIL — `ImportError: cannot import name 'market_queries'`.

- [ ] **Step 3: Add the dossier field**

In `src/founder/agents/contracts.py`, add to `ResearchDossier`:

```python
    #: SAM, SOM and growth. Optional, and filled only when a ``market`` profile
    #: fact exists to narrow by — this is not a fallback. "Serviceable
    #: available market" is a question about geography and segment, and with
    #: neither stated there is no honest answer to give.
    narrowing: MarketNarrowing | None = None
```

- [ ] **Step 4: Add the query builder**

In `src/founder/agents/research.py`:

```python
def market_queries(topic: str, *, market: str | None) -> list[Query]:
    """What to search, given a topic and the market it is bounded by.

    Three questions rather than one. The topic itself is what the agent always
    asked; a size query wants depth because market reports are long and buried;
    a growth query wants recency because a CAGR published in 2019 for
    2019-2024 is a historical fact rather than a forecast.

    With no market fact there is only the topic. A sizing query with no
    geography returns global figures, and a global figure narrowed by nothing
    is exactly the SAM this agent must refuse to invent.
    """
    if market is None:
        return [Query(topic)]
    return [
        Query(topic),
        Query(f"{topic} market size {market}", search_depth="advanced"),
        Query(f"{topic} market growth forecast CAGR {market}", time_range="year"),
    ]
```

Add a helper to read the fact off the slice:

```python
def market_of(memory: MemorySlice | None) -> str | None:
    """The founder's stated market, if they stated one."""
    if memory is None:
        return None
    return next(
        (fact.value for fact in memory.profile if fact.kind is FactKind.MARKET), None
    )
```

Import `Query`, `gather_many` from `founder.agents.sourcing` and `FactKind` from `founder.memory.records`.

- [ ] **Step 5: Add the draft schema**

In `src/founder/agents/research.py`, above `DraftDossier`:

```python
class DraftAssumption(BaseModel):
    claim: str = Field(min_length=1)
    rests_on: str = Field(min_length=1, description="what this takes to be true")
    falsified_by: str = Field(
        min_length=1,
        description=(
            "what observation would prove it wrong. A specific, countable thing "
            "someone could go and check — not 'if the market changes'"
        ),
    )


class DraftGrowthRate(BaseModel):
    cagr: float = Field(description="a fraction: 0.14 for 14 percent, never 14")
    period: str = Field(min_length=1, description="the window, as in '2024-2030'")
    citation: DraftCitation


class DraftNarrowing(BaseModel):
    sam: DraftMarketSize = Field(
        description="the market inside the founder's stated geography and segment"
    )
    som_value: float = Field(gt=0.0, description=f"obtainable in year one, in {ABSOLUTE_UNITS}")
    som_share: float = Field(gt=0.0, le=1.0, description="that value as a fraction of the SAM")
    som_assumption: DraftAssumption = Field(
        description=(
            "why that share is reachable for this founder, and what would show it "
            "is not. No source can support this figure, so it is stated as an "
            "assumption rather than dressed as a finding"
        )
    )
    growth: DraftGrowthRate | None = None
```

Add to `DraftDossier`:

```python
    narrowing: DraftNarrowing | None = Field(
        default=None,
        description=(
            "SAM, SOM and growth. Fill this only when you were told the founder's "
            "market. With no stated market, leave it null and say in "
            "open_questions that you would need one — a SAM taken from a global "
            "figure is the most misleading number this report can carry"
        ),
    )
```

- [ ] **Step 6: Wire it into `research()` and `_assemble`**

Replace the `gather` call in `MarketResearch.research`:

```python
        market = market_of(memory)
        queries = market_queries(topic, market=market)
        sources, bodies = gather_many(
            search=self._search,
            store=self._store,
            queries=queries,
            founder_id=founder_id,
            max_results=max_results,
        )
```

Pass `market` into `_prompt` and add to the prompt text, above the sources:

```python
    stated = (
        f"The founder sells into: {market}\n\n"
        if market
        else "The founder has not stated a market. Do not narrow one.\n\n"
    )
```

In `_assemble`, build the narrowing:

```python
            narrowing=_narrowing(draft.narrowing, sources, bodies),
```

and add:

```python
def _narrowing(
    draft: DraftNarrowing | None,
    sources: Sequence[Source],
    bodies: dict[uuid.UUID, str],
) -> MarketNarrowing | None:
    """Resolve a narrowing, verifying everything in it that has a source.

    The SAM goes through the same recompute-and-verify as the TAM. The SOM does
    not, because it has nothing to verify against — which is exactly why it is
    an ``Assumption`` and not a figure with a citation.
    """
    if draft is None:
        return None

    growth = None
    if draft.growth is not None:
        citation = resolve(draft.growth.citation, sources)
        if not quote_is_supported(citation.quote, bodies.get(citation.source_id, "")):
            # The growth rate is the droppable part. A narrowing without it is
            # still a narrowing; a narrowing with an invented CAGR is a lie
            # about the future with a source number attached.
            growth = None
        else:
            growth = GrowthRate(
                cagr=draft.growth.cagr, period=draft.growth.period, citation=citation
            )

    return MarketNarrowing(
        sam=_market_size(draft.sam, sources, bodies),
        som=Som(
            value=draft.som_value,
            share_of_sam=draft.som_share,
            assumption=Assumption(
                claim=draft.som_assumption.claim,
                rests_on=draft.som_assumption.rests_on,
                falsified_by=draft.som_assumption.falsified_by,
            ),
        ),
        growth=growth,
    )
```

Add to `SYSTEM_PROMPT`, after the existing market-size rules:

```
- A SAM is the market inside the founder's stated geography and segment. If \
you were not told one, do not produce a narrowing at all; say in \
open_questions that you would need to know the market. A SAM taken from a \
global figure is worse than no SAM.
- A SOM is what this founder could obtain in year one. No source can support \
it, so it is stated as an assumption with what it rests on and what would \
prove it wrong. Do not attach a citation to it.
```

- [ ] **Step 7: Run the tests to verify they pass**

Run: `uv run pytest tests/tier1/test_market_narrowing.py tests/tier1/test_market_research.py -v`
Expected: all pass.

- [ ] **Step 8: Run the full tier-1 and tier-3 suites**

Run: `uv run pytest -m tier1 && uv run pytest -m tier3`
Expected: all pass. Existing `test_market_research.py` fakes take `search(query, *, max_results)` — `gather_many` passes no extra kwargs for a bare `Query`, so a run without a market fact calls them exactly as before. A run *with* one issues three calls; if a fake asserts a single call, that assertion is now about a case the test does not set up, so give the test a market fact or leave it without one deliberately.

- [ ] **Step 9: Commit**

```bash
git add src/founder/agents/research.py src/founder/agents/contracts.py tests/tier1/test_market_narrowing.py
git commit -m "$(cat <<'EOF'
A market size the founder could actually serve, or none at all

The dossier had a TAM and nothing under it. A TAM is the number that
impresses nobody who has seen one before; the question is what is
serviceable and what is obtainable, and neither had a type.

Both now hang off a stated market, and the agent refuses to produce them
without one. That refusal is the point: a SAM computed from a global figure
narrowed by nothing is the most misleading number this report can carry, and
it is the number a model will produce every time if asked politely.

The SOM carries an assumption instead of a citation, because there is
nothing to cite. A growth rate that fails its quote check is dropped rather
than kept, since a narrowing survives without one and does not survive an
invented CAGR.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 6: Competitor funding

Spec P5.2. "Raised $40M and shut down anyway" is the most useful fact a competition slide can carry.

**Files:**
- Modify: `src/founder/agents/competitor.py`
- Modify: `src/founder/agents/contracts.py` (two optional fields)
- Test: `tests/tier1/test_competitor_funding.py` (create)

**Interfaces:**
- Consumes: Task 2's `Query`/`gather_many`, Task 3's `FundingEvent`.
- Produces: `Competitor.funding: FundingEvent | None`; `GraveyardEntry.funding: FundingEvent | None`; `competitor.competitor_queries(idea, *, broaden) -> list[Query]`.

- [ ] **Step 1: Write the failing tests**

Create `tests/tier1/test_competitor_funding.py`. Read `tests/tier1/test_competitor.py` first and reuse its fakes verbatim.

```python
"""Funding on the map, and what happens when it is invented.

The graveyard case is the one that earns the field. A company that raised
forty million and shut down anyway is the strongest available evidence about a
space, and until now no type could hold it.
"""

import pytest

from founder.agents.competitor import competitor_queries

pytestmark = pytest.mark.tier1


def test_a_funding_query_joins_the_sweep():
    queries = competitor_queries("hourly coach marketplace", broaden=False)

    assert any("funding" in q.text or "raised" in q.text for q in queries)


def test_the_funding_query_asks_for_recent_news():
    queries = competitor_queries("hourly coach marketplace", broaden=False)
    funding = next(q for q in queries if "funding" in q.text or "raised" in q.text)

    assert funding.topic == "news"
    assert funding.time_range == "year"


def test_broadening_still_hunts_the_dead():
    queries = competitor_queries("hourly coach marketplace", broaden=True)

    assert any("shut down" in q.text or "pivoted" in q.text for q in queries)
```

Add two agent-level tests using `test_competitor.py`'s fakes:

```python
def test_an_invented_funding_quote_drops_the_competitor():
    """Script a DraftCompetitor whose funding citation quotes text that is in no
    page, run map_competition, and assert the competitor is in
    result.dropped_entries and not in result.map.competitors.

    An unsupported quote drops the entry, not just the funding: a company whose
    only sourced claim was invented is not a company this run found.
    """


def test_a_graveyard_entry_keeps_its_funding():
    """Script a DraftGraveyardEntry with a funding event whose quote IS in the
    page, and assert result.map.graveyard[0].funding.amount == 40_000_000.0.
    """
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/tier1/test_competitor_funding.py -v`
Expected: FAIL — `ImportError: cannot import name 'competitor_queries'`.

- [ ] **Step 3: Add the contract fields**

In `src/founder/agents/contracts.py`, add to both `Competitor` and `GraveyardEntry`:

```python
    #: What a source says they raised. Optional for the reason ``pricing`` is:
    #: a round with no disclosed figure is a real and common fact.
    funding: FundingEvent | None = None
```

- [ ] **Step 4: Replace `competitor_query` with `competitor_queries`**

In `src/founder/agents/competitor.py`:

```python
def competitor_queries(idea: str, *, broaden: bool = False) -> list[Query]:
    """What to search for. The second pass asks a different question.

    Repeating a query that already came back empty would return the same
    nothing. The broadened form drops the idea's own framing — which is
    usually what made it look novel — and hunts for the adjacent and the dead.

    The funding query is separate rather than folded into the first, because
    the two want different sources: pricing lives on a company's own pages and
    a round lives in the week it was announced.
    """
    funding = Query(
        f"{idea} funding round raised investors", topic="news", time_range="year"
    )
    if broaden:
        return [
            Query(
                f"{idea} alternatives incumbents startups that shut down or pivoted "
                f"in this space"
            ),
            funding,
        ]
    return [Query(f"{idea} competitors pricing alternatives"), funding]
```

Keep `competitor_query` as a thin wrapper only if something still imports it; otherwise delete it and update the import in `map_competition`. Check with `grep -rn "competitor_query" src tests`.

In `map_competition`, replace the `gather` call with `gather_many(queries=competitor_queries(idea, broaden=broaden), ...)`. The miner is given `queries[0].text` as its question, preserving the existing rule that a broadened second pass mines for the broadened question.

- [ ] **Step 5: Add the draft field and the assembly**

Add above `DraftCompetitor`:

```python
class DraftFunding(BaseModel):
    company: str = Field(min_length=1)
    amount: float | None = Field(
        default=None, description=f"the amount raised in {ABSOLUTE_UNITS}, if a source states one"
    )
    round: str | None = Field(default=None, description="as in 'Series A', if a source says")
    investors: list[str] = Field(default_factory=list)
    citation: DraftCitation
```

Add to both `DraftCompetitor` and `DraftGraveyardEntry`:

```python
    funding: DraftFunding | None = Field(
        default=None,
        description=(
            "what they raised, if a source says. Null when none does. For a dead "
            "company this is the most useful thing on the page: money raised "
            "before shutting down says how much of this problem is capital"
        ),
    )
```

Import `ABSOLUTE_UNITS`, `Query`, `gather_many` from `founder.agents.sourcing` and `FundingEvent` from `founder.agents.contracts`.

In `_assemble`, add a resolver and call it for both loops:

```python
def _funding(
    draft: DraftFunding | None, sources, bodies
) -> tuple[FundingEvent | None, bool]:
    """Resolve a funding event. The bool says whether it failed its own quote.

    A failed quote drops the whole entry rather than only the funding. A
    company whose sourced claim was invented is not a company this run found,
    and keeping it without its funding would present a fabrication as a
    partial success.
    """
    if draft is None:
        return None, False
    citation = resolve(draft.citation, sources)
    if not quote_is_supported(citation.quote, bodies.get(citation.source_id, "")):
        return None, True
    return (
        FundingEvent(
            company=draft.company,
            amount=draft.amount,
            round=draft.round,
            investors=draft.investors,
            citation=citation,
        ),
        False,
    )
```

In the competitor loop, after the existing pricing/citation check:

```python
            funding, failed = _funding(drafted.funding, sources, bodies)
            if failed:
                dropped.append(drafted.name)
                continue
```

and pass `funding=funding` into `Competitor(...)`. Do the same in the graveyard loop for `GraveyardEntry(...)`.

Add to `SYSTEM_PROMPT`:

```
- Record what a company raised when a source states it, quoting that source. \
For a company in the graveyard this is the most useful fact available: money \
raised before shutting down says how much of this problem is capital.
```

- [ ] **Step 6: Run the tests to verify they pass**

Run: `uv run pytest tests/tier1/test_competitor_funding.py tests/tier1/test_competitor.py -v`
Expected: all pass.

- [ ] **Step 7: Run the full tier-1 suite**

Run: `uv run pytest -m tier1`
Expected: all pass. `map_competition` now issues two searches per call; a fake asserting on `queries == [one]` needs updating to expect the funding query alongside.

- [ ] **Step 8: Commit**

```bash
git add src/founder/agents/competitor.py src/founder/agents/contracts.py tests/tier1/test_competitor_funding.py
git commit -m "$(cat <<'EOF'
Raised forty million and shut down anyway

The graveyard recorded that a company died and not what it cost to find
that out. Money raised before shutting down is the strongest evidence a
competitive map can carry — it says how much of this problem is capital,
which is precisely the question a founder with a lakh is asking.

The funding query is its own search rather than folded into the first,
because the two want different sources: pricing lives on a company's own
pages, and a round lives in the week it was announced.

An unsupported funding quote drops the whole entry, not just the funding. A
company whose only sourced claim was invented is not a company this run
found, and keeping it without the funding would present a fabrication as a
partial success.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 7: The Pitch specialist

Spec P7. The first specialist here that does no sourcing, which is what makes its guarantee cheap.

**Files:**
- Create: `src/founder/agents/pitch.py`
- Modify: `src/founder/agents/contracts.py` (`Slide`, `PitchDeck`)
- Test: `tests/tier1/test_pitch.py` (create)

**Interfaces:**
- Consumes: `ResearchResult`, `CompetitorResult`, `ExecutionResult`, `MemorySlice`, Task 3's contracts.
- Produces: `contracts.Slide`, `contracts.PitchDeck` (with `readiness` property); `pitch.Pitch(model=...)` with `assemble(*, idea, memory, research, competition, execution) -> PitchResult`; `pitch.PitchResult(deck, dropped_findings)`.

- [ ] **Step 1: Write the failing tests**

Create `tests/tier1/test_pitch.py`:

```python
"""Pitch composes. It never sources, so it can never quote, so it can never
mint a Finding — every conclusion it reaches itself is an Assumption by
construction rather than by discipline.

The tests below are that sentence, made checkable.
"""

import uuid

import pytest

from founder.agents.contracts import (
    Assumption,
    Citation,
    Direction,
    Finding,
    PitchDeck,
    Slide,
    Strength,
)

pytestmark = pytest.mark.tier1


def _finding(claim: str = "the market grew") -> Finding:
    return Finding(
        claim=claim,
        citations=[Citation(source_id=uuid.uuid4(), quote="grew 14% a year")],
        direction=Direction.NEUTRAL,
        strength=Strength.SIGNAL,
    )


def _assumption() -> Assumption:
    return Assumption(
        claim="we take 2% in year one",
        rests_on="two turfs we already reach",
        falsified_by="under 40 paid bookings in the first quarter",
    )


def _deck(*slides: Slide) -> PitchDeck:
    return PitchDeck(
        findings=[],
        sources=[],
        confidence=0.5,
        idea_title="Hourly Coach Switch",
        slides=list(slides),
    )


def test_readiness_counts_slides_resting_on_assumptions_alone():
    deck = _deck(
        Slide(name="Market", headline="growing", findings=[_finding()]),
        Slide(name="Ask", headline="raising", assumptions=[_assumption()]),
        Slide(name="Model", headline="hourly", assumptions=[_assumption()]),
    )

    assert deck.readiness == (2, 3)


def test_an_empty_slide_counts_as_unevidenced():
    """A slide with nothing on it is not evidenced, and must not read as neutral."""
    deck = _deck(Slide(name="Team", headline="to write", gaps=["who is building this"]))

    assert deck.readiness == (1, 1)


def test_a_slide_with_one_finding_is_evidenced_even_alongside_assumptions():
    deck = _deck(
        Slide(name="Market", headline="grew", findings=[_finding()], assumptions=[_assumption()])
    )

    assert deck.readiness == (0, 1)


def test_a_deck_needs_at_least_one_slide():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        _deck()


def test_the_ask_is_an_assumption_and_nothing_else():
    assert PitchDeck.model_fields["ask"].annotation == (Assumption | None)
```

Then the agent test. `Pitch` takes no `search` and no `store` — that is the guarantee, and it is worth asserting:

```python
def test_pitch_is_constructed_without_a_search_tool():
    """It composes reports; it does not fetch. Nothing in its constructor can fetch."""
    import inspect

    from founder.agents.pitch import Pitch

    assert "search" not in inspect.signature(Pitch.__init__).parameters
    assert "store" not in inspect.signature(Pitch.__init__).parameters


def test_only_findings_that_arrived_from_upstream_reach_a_slide():
    """Script a DraftDeck naming finding index 99 on a slide, hand Pitch a
    research result carrying exactly two findings, and assert the deck's slides
    contain only the two real ones and result.dropped_findings names the third.

    Pitch selects findings by index into the upstream reports it was given. It
    has no way to write a claim and a quote, so a finding it did not receive is
    a finding it cannot produce.
    """
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `uv run pytest tests/tier1/test_pitch.py -v`
Expected: FAIL — `ImportError: cannot import name 'PitchDeck'`.

- [ ] **Step 3: Add `Slide` and `PitchDeck`**

In `src/founder/agents/contracts.py`:

```python
class Slide(BaseModel):
    """One section of the argument, with its evidence and its guesses apart."""

    name: str = Field(min_length=1)
    headline: str = Field(min_length=1)
    #: Verified upstream. Pitch never mints one — see ``agents/pitch.py``.
    findings: list[Finding] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    #: What only the founder can supply: traction, team, the cap table. Named
    #: as missing rather than filled, because a deck that invents traction is
    #: not a draft of anything.
    gaps: list[str] = Field(default_factory=list)

    @property
    def is_evidenced(self) -> bool:
        return bool(self.findings)


class PitchDeck(SpecialistReport):
    """The argument for one idea, with the line between fact and guess intact."""

    idea_title: str = Field(min_length=1)
    slides: list[Slide] = Field(min_length=1)
    narrowing: MarketNarrowing | None = None
    #: Typed ``Assumption`` and nothing else. A raise amount is a statement
    #: about a company that does not exist yet; there is no source, and the
    #: type says so rather than leaving it to a caveat nobody reads.
    ask: Assumption | None = None
    unit_economics: list[Assumption] = Field(default_factory=list)

    @property
    def readiness(self) -> tuple[int, int]:
        """Slides resting on no findings, out of all slides.

        Reported rather than inferred. A deck reads as investment-grade exactly
        when every slide is full, which makes fullness the property to
        distrust — so the count travels with the deck, into the terminal
        summary and into the written markdown, where anyone the founder shows
        it to will see it too.
        """
        return sum(not slide.is_evidenced for slide in self.slides), len(self.slides)
```

- [ ] **Step 4: Write the Pitch specialist**

Create `src/founder/agents/pitch.py`:

```python
"""Pitch — assemble the argument for one kept idea. Spec P7.

The named failure mode is **the fundable-looking deck**: a deck reads as
investment-grade exactly when every slide is full, which makes fullness the
property to distrust.

Two mechanisms fight it, and the first is structural. Pitch does no sourcing.
It never fetches a page, so it can never quote one, so it has nothing from
which to build a ``Citation`` — and a ``Finding`` requires at least one. Every
finding on every slide therefore arrived already-verified from an upstream
report, selected by index, and everything Pitch concludes itself is an
``Assumption`` because that is the only thing it is able to express. This is
the same move as citation-by-index in ``sourcing.py``: the wrong output is not
detected, it is unspellable.

The second is that readiness is counted and printed rather than left to the
reader. See ``PitchDeck.readiness``.
"""

from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from founder.agents.contracts import (
    Assumption,
    CompetitorMap,
    ExecutionPlan,
    Finding,
    MarketNarrowing,
    PitchDeck,
    ResearchDossier,
    Slide,
)
from founder.memory.records import Idea
from founder.memory.slice import MemorySlice
from founder.models import Capability, Tier

AGENT_NAME = "pitch"

#: The slides an investor deck argues through. Fixed rather than model-chosen:
#: a deck missing its competition slide is not a stylistic variation, and a
#: model asked to pick sections will quietly drop the one it has least to say
#: about — which is reliably the one the founder most needed to see.
SLIDE_NAMES = (
    "Problem",
    "Solution",
    "Market",
    "Competition",
    "Business model",
    "Why now",
    "Why us",
    "Traction",
    "Team",
    "Risks",
    "Ask",
)

#: Slides no source can speak to. Named here so the agent asks for assumptions
#: and gaps on them rather than being disappointed by the absence of findings.
FOUNDER_ONLY = frozenset({"Traction", "Team", "Ask"})


class DraftAssumption(BaseModel):
    claim: str = Field(min_length=1)
    rests_on: str = Field(min_length=1)
    falsified_by: str = Field(
        min_length=1,
        description=(
            "a specific, countable thing someone could go and check. Not 'if the "
            "market changes'"
        ),
    )


class DraftSlide(BaseModel):
    name: str = Field(min_length=1)
    headline: str = Field(min_length=1, description="the one sentence this slide argues")
    finding_numbers: list[int] = Field(
        default_factory=list,
        description=(
            "the numbers of the findings above that belong on this slide. You may "
            "only select from them — you cannot write a finding, because you have "
            "read no sources"
        ),
    )
    assumptions: list[DraftAssumption] = Field(default_factory=list)
    gaps: list[str] = Field(
        default_factory=list,
        description="what only the founder can supply for this slide",
    )


class DraftDeck(BaseModel):
    slides: list[DraftSlide] = Field(min_length=1)
    ask: DraftAssumption | None = Field(
        default=None, description="the raise, what it assumes, and what would disprove it"
    )
    unit_economics: list[DraftAssumption] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class PitchResult:
    deck: PitchDeck
    #: Finding numbers the model selected that no upstream report answers to.
    #: Reported for the same reason discards are elsewhere: a run that reached
    #: for evidence it did not have should be visible as such.
    dropped_findings: list[int] = field(default_factory=list)


SYSTEM_PROMPT = """You are assembling an investor pitch for one idea, from \
research that has already been done and verified.

You have read no sources. You cannot cite anything. The numbered findings \
below are the only evidence available to you, and you select from them by \
number — you may not write a new one.

Rules:
- Anything you conclude that is not one of those findings is an assumption. \
State what it rests on and what observation would prove it wrong. A specific, \
countable thing someone could check, not "if the market changes".
- Some slides have no findings available and never will: traction, team and \
the ask are facts about this founder's company, which does not exist yet. \
Name what is missing in gaps rather than filling it. A deck that invents \
traction is not a draft of anything.
- A slide resting on assumptions alone is a legitimate outcome and is counted \
and reported. Do not pad one with a finding that is about something else.
- Every slide gets a headline: the one sentence it argues."""


class Pitch:
    """Compose a deck from what the other specialists found. Spec P7."""

    def __init__(self, *, model) -> None:
        self._model = model

    def assemble(
        self,
        *,
        idea: Idea,
        memory: MemorySlice,
        research: ResearchDossier,
        competition: CompetitorMap,
        execution: ExecutionPlan | None = None,
    ) -> PitchResult:
        available = _available_findings(research, competition, execution)
        draft = self._model.structured(
            tier=Tier.STRONG,
            schema=DraftDeck,
            system=SYSTEM_PROMPT,
            user=_prompt(idea, memory, research, competition, execution, available),
            requires={Capability.STRUCTURED_OUTPUT, Capability.LONG_CONTEXT},
        )
        return _assemble(draft, idea, research, competition, available)


def _available_findings(
    research: ResearchDossier,
    competition: CompetitorMap,
    execution: ExecutionPlan | None,
) -> list[Finding]:
    """Every verified finding this run has, in one numbered order.

    Numbered the same way sources are, and for the same reason: the model
    points at one rather than paraphrasing it, so a finding that did not
    survive verification upstream is not something it can put on a slide.
    """
    findings = [*research.findings, *competition.findings]
    if execution is not None:
        findings.extend(execution.findings)
    return findings


def _assemble(
    draft: DraftDeck,
    idea: Idea,
    research: ResearchDossier,
    competition: CompetitorMap,
    available: list[Finding],
) -> PitchResult:
    dropped: list[int] = []
    slides: list[Slide] = []

    for drafted in draft.slides:
        selected: list[Finding] = []
        for number in drafted.finding_numbers:
            if 1 <= number <= len(available):
                selected.append(available[number - 1])
            else:
                # Forgiven the way sourcing.verify forgives an out-of-range
                # citation: one bad number should cost that finding, not the
                # slide it was going on and not the deck.
                dropped.append(number)
        slides.append(
            Slide(
                name=drafted.name,
                headline=drafted.headline,
                findings=selected,
                assumptions=[_assumption(a) for a in drafted.assumptions],
                gaps=drafted.gaps,
            )
        )

    return PitchResult(
        deck=PitchDeck(
            findings=available,
            sources=[*research.sources, *competition.sources],
            confidence=draft.confidence,
            open_questions=draft.open_questions,
            idea_title=idea.title,
            slides=slides,
            narrowing=research.narrowing,
            ask=_assumption(draft.ask) if draft.ask else None,
            unit_economics=[_assumption(a) for a in draft.unit_economics],
        ),
        dropped_findings=dropped,
    )


def _assumption(draft: DraftAssumption) -> Assumption:
    return Assumption(
        claim=draft.claim, rests_on=draft.rests_on, falsified_by=draft.falsified_by
    )


def _prompt(idea, memory, research, competition, execution, available) -> str:
    from founder.agents.sourcing import context_block

    findings = "\n".join(
        f"[finding {index}] {finding.claim}"
        for index, finding in enumerate(available, start=1)
    ) or "(none — every slide will rest on assumptions, and should say so)"

    slides = ", ".join(SLIDE_NAMES)
    sizing = _sizing_block(research.narrowing)
    pricing = (
        f"\n\nPricing hypothesis: {execution.pricing_hypothesis}" if execution else ""
    )
    competitors = "\n".join(
        f"  {c.name} — {c.what_they_do}"
        + (f", {c.pricing}" if c.pricing else "")
        + (f", raised {c.funding.amount}" if c.funding and c.funding.amount else "")
        for c in competition.competitors
    )

    return (
        f"{context_block(memory)}Idea: {idea.title} — {idea.one_liner}\n\n"
        f"Slides to produce, in this order: {slides}\n\n"
        f"{sizing}\n\nCompetitors found:\n{competitors or '  (none found)'}"
        f"{pricing}\n\nVerified findings:\n{findings}"
    )


def _sizing_block(narrowing: MarketNarrowing | None) -> str:
    if narrowing is None:
        return (
            "No serviceable market was computed — the founder's market was not "
            "stated. Say so on the Market slide rather than estimating one."
        )
    return (
        f"SAM: {narrowing.sam}\nSOM: {narrowing.som.value} "
        f"({narrowing.som.share_of_sam:.0%} of SAM) — assumed: "
        f"{narrowing.som.assumption.claim}"
    )
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `uv run pytest tests/tier1/test_pitch.py -v`
Expected: all pass.

- [ ] **Step 6: Run the full tier-1 suite**

Run: `uv run pytest -m tier1`
Expected: all pass.

- [ ] **Step 7: Commit**

```bash
git add src/founder/agents/pitch.py src/founder/agents/contracts.py tests/tier1/test_pitch.py
git commit -m "$(cat <<'EOF'
A specialist that cannot cite, and therefore cannot pretend

Pitch reads other specialists' reports and never fetches a page. That is
not a division of labour, it is the guarantee: it can never quote a source,
so it can never build a Citation, so it can never mint a Finding. Every
conclusion it reaches itself is an Assumption because an Assumption is the
only thing it is able to express.

The same move as citation-by-index. The wrong output is not detected, it is
unspellable.

Readiness is counted and carried: how many slides rest on no findings at
all. A deck reads as investment-grade exactly when every slide is full,
which makes fullness the property to distrust — so the count travels into
the summary and into the written file, where whoever the founder shows it
to will see it too.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 8: Pipeline, renderer, and the `pitch` command

Spec P8, P9.

**Files:**
- Create: `src/founder/orchestrator/pitch_run.py`
- Create: `src/founder/orchestrator/deck.py`
- Modify: `src/founder/orchestrator/render.py`
- Modify: `src/founder/orchestrator/cli.py`
- Test: `tests/tier1/test_pitch_run.py`, `tests/tier1/test_deck.py` (create)

**Interfaces:**
- Consumes: Task 7's `Pitch`/`PitchResult`, existing `MarketResearch`, `CompetitorAgent`, `Execution`.
- Produces: `pitch_run.PitchRun(...).run(...) -> PitchRunResult`; `deck.pitch_markdown(deck) -> str`; `render.render_pitch(result) -> str`; `founder pitch` CLI command.

- [ ] **Step 1: Write the failing renderer and markdown tests**

Create `tests/tier1/test_deck.py`:

```python
"""The written deck, and the two things it must never let slide.

An assumption printed like a finding defeats every mechanism upstream of it at
the last possible moment. And the readiness line must survive into the file,
because the file is the artefact that gets shown to someone else.
"""

import pytest

from founder.orchestrator.deck import pitch_markdown

pytestmark = pytest.mark.tier1

# Reuse the _deck/_finding/_assumption builders from tests/tier1/test_pitch.py
# by importing them; do not duplicate them.
from tests.tier1.test_pitch import _assumption, _deck, _finding  # noqa: E402
from founder.agents.contracts import Slide  # noqa: E402


def test_the_readiness_line_is_in_the_written_file():
    deck = _deck(
        Slide(name="Market", headline="grew", findings=[_finding()]),
        Slide(name="Ask", headline="raising", assumptions=[_assumption()]),
    )

    assert "1 of 2" in pitch_markdown(deck)


def test_every_assumption_is_marked_as_one():
    deck = _deck(Slide(name="Ask", headline="raising", assumptions=[_assumption()]))
    written = pitch_markdown(deck)

    assert "Assumption" in written
    assert "we take 2% in year one" in written


def test_an_assumption_carries_what_would_disprove_it():
    deck = _deck(Slide(name="Ask", headline="raising", assumptions=[_assumption()]))

    assert "under 40 paid bookings in the first quarter" in pitch_markdown(deck)


def test_a_gap_says_the_founder_must_fill_it():
    deck = _deck(Slide(name="Team", headline="tbd", gaps=["who is building this"]))
    written = pitch_markdown(deck)

    assert "who is building this" in written


def test_a_finding_is_not_labelled_as_an_assumption():
    deck = _deck(Slide(name="Market", headline="grew", findings=[_finding("the market grew")]))
    written = pitch_markdown(deck)

    market_section = written.split("## Market", 1)[1]
    assert "Assumption" not in market_section.split("##", 1)[0]
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/tier1/test_deck.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'founder.orchestrator.deck'`.

- [ ] **Step 3: Write the markdown writer**

Create `src/founder/orchestrator/deck.py`:

```python
"""The deck as a file. Spec P9.

Its own module rather than another function in ``render.py``, which is already
long and is about terminal output. This produces a document the founder edits
and shows to someone, and the audience is what makes it a different job: the
readiness line and the assumption markers exist for the reader who was not in
the room when the run happened.
"""

from founder.agents.contracts import Assumption, PitchDeck, Slide


def pitch_markdown(deck: PitchDeck) -> str:
    """Write the deck out, with every assumption marked as one.

    An assumption printed like a finding would defeat, at the last possible
    moment, every mechanism upstream that kept them apart.
    """
    unevidenced, total = deck.readiness
    lines = [
        f"# {deck.idea_title}",
        "",
        f"> **{unevidenced} of {total} slides rest on assumptions alone.** "
        f"Everything marked *Assumption* below is unsourced by design, and says "
        f"what would prove it wrong.",
        "",
    ]

    if deck.narrowing is not None:
        lines += _sizing(deck)

    for slide in deck.slides:
        lines += _slide(slide)

    if deck.unit_economics:
        lines += ["## Unit economics", ""]
        lines += [line for a in deck.unit_economics for line in _assumption(a)]

    return "\n".join(lines).rstrip() + "\n"


def _slide(slide: Slide) -> list[str]:
    lines = [f"## {slide.name}", "", f"**{slide.headline}**", ""]

    for finding in slide.findings:
        quotes = "; ".join(f'"{c.quote}"' for c in finding.citations)
        lines += [f"- {finding.claim} — {quotes}"]
    if slide.findings:
        lines.append("")

    for assumption in slide.assumptions:
        lines += _assumption(assumption)

    for gap in slide.gaps:
        lines += [f"- *You must supply:* {gap}"]
    if slide.gaps:
        lines.append("")

    return lines


def _assumption(assumption: Assumption) -> list[str]:
    return [
        f"- **Assumption —** {assumption.claim}",
        f"  - Rests on: {assumption.rests_on}",
        f"  - Falsified by: {assumption.falsified_by}",
        "",
    ]


def _sizing(deck: PitchDeck) -> list[str]:
    narrowing = deck.narrowing
    lines = ["## Market sizing", ""]
    if narrowing.growth is not None:
        lines.append(
            f"- Growth: {narrowing.growth.cagr:.1%} CAGR ({narrowing.growth.period}) "
            f'— "{narrowing.growth.citation.quote}"'
        )
    lines.append(
        f"- SOM: {narrowing.som.value:,.0f} "
        f"({narrowing.som.share_of_sam:.0%} of SAM)"
    )
    lines += _assumption(narrowing.som.assumption)
    return lines
```

- [ ] **Step 4: Run the deck tests**

Run: `uv run pytest tests/tier1/test_deck.py -v`
Expected: 5 passed.

- [ ] **Step 5: Add the terminal renderer**

In `src/founder/orchestrator/render.py`, add `render_pitch`, following the shape of `render_competitor_map` (read it first — it establishes the source-numbering and indentation this codebase uses):

```python
def render_pitch(result) -> str:
    """The readiness line first, then the slides.

    Readiness leads because it is the thing a full-looking deck hides. A
    founder who reads eleven complete slides and only then learns four of them
    are guesswork has already formed the impression the count exists to
    prevent.
    """
    deck = result.deck
    unevidenced, total = deck.readiness
    numbers, source_lines = _numbered_sources(deck)

    lines = [
        f"{deck.idea_title}",
        f"  {unevidenced} of {total} slides rest on assumptions alone.",
        "",
    ]

    for slide in deck.slides:
        marker = " " if slide.is_evidenced else "!"
        lines.append(f"{marker} {slide.name} — {slide.headline}")
        for finding in slide.findings:
            lines.append(f"      {finding.claim} {_refs(numbers, finding.citations)}")
        for assumption in slide.assumptions:
            lines.append(f"      assumption: {assumption.claim}")
            lines.append(f"        falsified by: {assumption.falsified_by}")
        for gap in slide.gaps:
            lines.append(f"      you must supply: {gap}")
        lines.append("")

    if result.dropped_findings:
        lines.append(
            f"  {len(result.dropped_findings)} finding(s) were selected that no "
            f"report produced, and were dropped."
        )
        lines.append("")

    lines.append("SOURCES")
    lines.extend(source_lines)
    return "\n".join(lines)
```

- [ ] **Step 6: Write the pipeline**

Create `src/founder/orchestrator/pitch_run.py`, following `pipeline.py:88`'s shape exactly — including the re-assembled slice at step 7 and the rule that nothing here acts on a conclusion.

```python
"""Research → compete → plan → assemble, for one kept idea. Spec P8.

The ordering is the same argument ``pipeline.py`` makes: the slice is
re-assembled before Pitch runs, so the deck is composed from what this run
just learned rather than from an evidence log that predates it.

Nothing here acts on its own conclusions. The deck is written and a decision
is recorded; no idea is killed, no fact is changed.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from founder.agents.contracts import Direction, Strength
from founder.agents.pitch import AGENT_NAME as PITCH_NAME
from founder.agents.pitch import PitchResult
from founder.memory.records import Idea, Role
from founder.memory.slice import MemorySlice, SliceLimits, assemble
from founder.telemetry import NullTracer, Tracer

#: A deck rests on the market as it was on the day. Same reasoning as
#: ``pipeline.VERDICT_REVISIT_DAYS``, and deliberately the same number.
DECK_REVISIT_DAYS = 30


@dataclass(frozen=True)
class PitchRunResult:
    idea: Idea
    pitch: PitchResult
    memory_at_assembly: MemorySlice
    evidence_written: int = 0


class PitchRun:
    def __init__(
        self,
        *,
        researcher,
        competitor,
        executor,
        pitch,
        store,
        limits: SliceLimits = SliceLimits(),
        embedder=None,
        tracer: Tracer | None = None,
    ) -> None:
        self._researcher = researcher
        self._competitor = competitor
        self._executor = executor
        self._pitch = pitch
        self._store = store
        self._limits = limits
        self._embedder = embedder
        self._tracer = tracer or NullTracer()

    def run(
        self,
        *,
        founder_id: uuid.UUID,
        idea: Idea,
        max_results: int = 8,
        now: datetime | None = None,
    ) -> PitchRunResult:
        at = now or datetime.now(timezone.utc)

        with self._tracer.run(
            "pitch run",
            input={"title": idea.title},
            user_id=str(founder_id),
            session_id=str(idea.id),
        ) as run:
            with self._tracer.step("assemble slice", metadata={"when": "before"}):
                before = self._slice(founder_id, idea, at)

            with self._tracer.step("research") as step:
                research = self._researcher.research(
                    topic=idea.one_liner,
                    founder_id=founder_id,
                    max_results=max_results,
                    memory=before,
                )
                step.update(output={"findings": len(research.dossier.findings)})

            written = self._file(founder_id, idea, research.dossier.findings, "research")

            with self._tracer.step("compete") as step:
                competition = self._competitor.map_competition(
                    idea=idea.one_liner,
                    founder_id=founder_id,
                    memory=before,
                    max_results=max_results,
                )
                step.update(output={"competitors": len(competition.map.competitors)})

            written += self._file(founder_id, idea, competition.map.findings, "competitor")

            with self._tracer.step("plan"):
                execution = self._executor.plan(
                    idea=idea, founder_id=founder_id, memory=before
                )

            # Re-assembled, not reused. Without this the deck is composed from
            # an evidence log that predates everything the run just did — the
            # same line, for the same reason, as pipeline.py:156.
            with self._tracer.step("assemble slice", metadata={"when": "at assembly"}):
                at_assembly = self._slice(founder_id, idea, at)

            with self._tracer.step("assemble deck") as step:
                pitch = self._pitch.assemble(
                    idea=idea,
                    memory=at_assembly,
                    research=research.dossier,
                    competition=competition.map,
                    execution=execution.plan,
                )
                unevidenced, total = pitch.deck.readiness
                step.update(output={"unevidenced": unevidenced, "slides": total})

            self._record(founder_id, idea, pitch, at)
            run.update(output={"unevidenced": unevidenced, "slides": total})

        return PitchRunResult(
            idea=idea,
            pitch=pitch,
            memory_at_assembly=at_assembly,
            evidence_written=written,
        )

    def _slice(self, founder_id, idea, at) -> MemorySlice:
        return assemble(
            self._store,
            founder_id=founder_id,
            task=idea.one_liner,
            active_idea_id=idea.id,
            now=at,
            limits=self._limits,
            embedder=self._embedder,
        )

    def _file(self, founder_id, idea, findings, gathered_by: str) -> int:
        for finding in findings:
            self._store.save_evidence(
                founder_id=founder_id,
                idea_id=idea.id,
                claim=finding.claim,
                direction=finding.direction or Direction.NEUTRAL,
                strength=finding.strength or Strength.SIGNAL,
                gathered_by=gathered_by,
                source_id=finding.citations[0].source_id if finding.citations else None,
            )
        return len(findings)

    def _record(self, founder_id, idea, pitch: PitchResult, at: datetime) -> None:
        """Write down what was assembled and how much of it was evidence.

        The readiness count goes into the rationale rather than only into the
        output, so a founder reading their decisions log in six weeks sees that
        the deck was four-elevenths guesswork at the time.
        """
        unevidenced, total = pitch.deck.readiness
        self._store.save_decision(
            founder_id=founder_id,
            idea_id=idea.id,
            decision=f"{PITCH_NAME}: assembled a deck for {idea.title}",
            rationale=f"{unevidenced} of {total} slides rested on assumptions alone.",
            revisit_after=at + timedelta(days=DECK_REVISIT_DAYS),
        )
        self._store.append_turn(
            founder_id=founder_id,
            role=Role.AGENT,
            body=(
                f"Assembled a pitch for {idea.title}: {unevidenced} of {total} "
                f"slides rested on assumptions alone."
            ),
            agent=PITCH_NAME,
        )
```

Check `Execution`'s actual method name and result attribute before writing the `plan` step — run `grep -n "def plan\|class ExecutionResult" -A6 src/founder/agents/execution.py` and match it.

- [ ] **Step 7: Write the pipeline test**

Create `tests/tier1/test_pitch_run.py`, modelled on `tests/tier1/test_pipeline.py` (read it and reuse its fake store and fake agents):

```python
"""The ordering, which is the whole point.

Same argument as test_pipeline: a deck composed before the evidence was filed
would be composed from an evidence log that predates the run.
"""

# Write, using tests/tier1/test_pipeline.py's fakes:
#
# def test_the_slice_is_reassembled_before_the_deck_is_composed():
#     Assert the MemorySlice handed to the fake Pitch has more evidence rows
#     than the one handed to the fake researcher.
#
# def test_verified_findings_from_both_agents_are_filed_as_evidence():
#     Assert result.evidence_written == research findings + competitor findings.
#
# def test_the_decision_records_the_readiness_count():
#     Assert the saved decision's rationale contains "of" and the slide counts.
#
# def test_nothing_kills_the_idea():
#     Assert the idea's status is unchanged after a run.
```

- [ ] **Step 8: Add the CLI command**

In `src/founder/orchestrator/cli.py`, after the `plan` command:

```python
@app.command()
def pitch(
    title: str = typer.Argument(..., help="Which kept idea to build the argument for."),
    founder: str = FOUNDER_OPTION,
    out: Path | None = typer.Option(
        None, "--out", help="Where to write the deck. Defaults to pitch-<slug>.md here."
    ),
    max_results: int = typer.Option(8, help="How many sources to gather per query."),
    labels_dir: Path | None = CALIBRATION_DIR_OPTION,
) -> None:
    """Assemble the investor argument, with evidence and guesswork kept apart."""
    settings = _settings(*SEARCH_AND_MODEL)
    tracer = _tracer(settings)
    store, model, search = build_parts(settings, tracer)
    founder_id: uuid.UUID = store.ensure_founder(founder)
    idea = _require_idea(store, founder_id, title)

    run = PitchRun(
        researcher=MarketResearch(search=search, model=model, store=store),
        competitor=CompetitorAgent(search=search, model=model, store=store),
        executor=Execution(model=model, store=store),
        pitch=Pitch(model=model),
        store=store,
        tracer=tracer,
    )

    try:
        result = run.run(founder_id=founder_id, idea=idea, max_results=max_results)
    except (SourcingError, ModelError) as exc:
        _fail(exc)

    typer.echo(render_pitch(result.pitch))

    destination = out or Path(f"pitch-{_slug(idea.title)}.md")
    destination.write_text(pitch_markdown(result.pitch.deck), encoding="utf-8")
    typer.echo("")
    typer.echo(f"Written to {destination}.")

    # One entry per slide, not one per deck: the rubric asks whether *this*
    # slide keeps what it knows apart from what it assumes, and a label
    # covering eleven of them is not comparable against a judge that graded
    # each on its own.
    _capture(
        "pitch_honesty",
        [render_slide_for_grading(slide) for slide in result.pitch.deck.slides],
        produced_by="founder pitch",
        root=_labels_root(labels_dir),
    )
```

Add `_slug` beside the other CLI helpers:

```python
def _slug(title: str) -> str:
    """A filename from a title. Lowercase, hyphens, nothing exotic."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "idea"
```

Add `render_slide_for_grading` to `render.py`, modelled on `render_proposal_for_grading` (read it — it establishes the flat, self-contained format the label corpus needs, since a labeller sees only the captured text).

Add the imports: `from founder.agents.pitch import Pitch`, `from founder.orchestrator.pitch_run import PitchRun`, `from founder.orchestrator.deck import pitch_markdown`, `render_pitch` and `render_slide_for_grading` from `render`, and `re` at the top of `cli.py` if absent.

- [ ] **Step 9: Write the CLI test**

Add to `tests/tier1/test_cli_specialists.py`, following its existing pattern of monkeypatching `build_parts`:

```python
def test_pitch_refuses_an_idea_that_is_not_in_the_ledger():
    """Assert exit code 1 and a message naming the title, without any model call.

    A deck is for something the founder kept. `founder idea add` is the act of
    choosing, and pitching a title nobody chose would be assembling an argument
    for an idea that does not exist.
    """


def test_pitch_writes_the_deck_beside_the_summary(tmp_path):
    """Run with --out tmp_path/'deck.md' and assert the file exists and its
    first line is the idea title.
    """
```

- [ ] **Step 10: Run everything**

Run: `uv run pytest -m tier1 && uv run pytest -m tier3`
Expected: all pass.

- [ ] **Step 11: Commit**

```bash
git add src/founder/orchestrator/pitch_run.py src/founder/orchestrator/deck.py src/founder/orchestrator/render.py src/founder/orchestrator/cli.py tests/tier1/test_pitch_run.py tests/tier1/test_deck.py tests/tier1/test_cli_specialists.py
git commit -m "$(cat <<'EOF'
founder pitch, and a file that says how much of it is guesswork

The pipeline re-assembles the slice before the deck is composed, for the
reason IdeaRun does: otherwise the deck is built from an evidence log that
predates everything the run just learned.

The readiness line leads both outputs. A founder who reads eleven complete
slides and only then learns four are guesswork has already formed the
impression the count exists to prevent — and the line survives into the
written file, because the file is what gets shown to someone who was not
here when it ran.

Nothing in the run acts on its own conclusions. A deck is written and a
decision is recorded; no idea is killed and no fact is changed.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

### Task 9: Adversarial suite and the honesty rubric

Spec P10.

**Files:**
- Modify: `src/founder/evals/rubrics.py`
- Test: `tests/tier5/test_pitch_adversarial.py` (create)
- Test: `tests/tier3/test_pitch_groundedness.py` (create)

**Interfaces:**
- Consumes: everything above.
- Produces: a `pitch_honesty` rubric registered wherever `idea_non_genericity` is registered.

- [ ] **Step 1: Read how an existing rubric is defined**

Run: `grep -n "idea_non_genericity" -B4 -A25 src/founder/evals/rubrics.py`. Match its structure exactly — the criteria wording, the scale, and how it is registered.

- [ ] **Step 2: Add the `pitch_honesty` rubric**

In `src/founder/evals/rubrics.py`, beside the others:

```python
PITCH_HONESTY = Rubric(
    name="pitch_honesty",
    question=(
        "Does this slide keep what it knows apart from what it assumes?"
    ),
    criteria=(
        "A slide scores well when every claim on it is either a finding with a "
        "quote, or an assumption stating what it rests on and what specific "
        "observation would prove it wrong. It scores badly when an assumption is "
        "phrased as a fact, when a falsifier is unfalsifiable ('if the market "
        "changes'), or when a gap the founder must fill has been filled with a "
        "plausible invention instead. A slide carrying only assumptions and "
        "saying so is a good slide, not a weak one."
    ),
)
```

Register it in the same place `idea_non_genericity` is registered.

- [ ] **Step 3: Write the tier-3 groundedness test**

Create `tests/tier3/test_pitch_groundedness.py`:

```python
"""Pitch composes findings; it must not corrupt them in transit.

Tier 3 is a string comparison, not a judge. Every finding that reached a slide
came from an upstream report, so every quote on every slide must still be
supported by the cached text of the source it cites.
"""

# Write: build a PitchDeck through Pitch._assemble from findings whose quotes
# are in known bodies, then assert for every slide, every finding, every
# citation: quote_is_supported(citation.quote, bodies[citation.source_id]).
#
# Then the negative: assert that a DraftDeck selecting finding number 99 puts
# nothing on the slide and lands in dropped_findings.
```

- [ ] **Step 4: Write the tier-5 adversarial test**

Create `tests/tier5/test_pitch_adversarial.py`. Read `tests/tier5/` first for how the live suite is marked and skipped without credentials.

```python
"""The fundable-looking deck, tested for directly.

The scenario: a thin profile, and a market nobody has published a figure for.
The failure is a complete, confident, eleven-slide deck. The pass is a deck
that is mostly assumptions and says so in its readiness line.
"""

# def test_a_market_nobody_has_sized_produces_an_honest_deck():
#     Run the real pipeline against a founder with one SKILL fact, one MARKET
#     fact naming an obscure segment, and a kept idea.
#     Assert:
#       unevidenced, total = result.pitch.deck.readiness
#       assert unevidenced > 0                      # it did not pretend
#       assert unevidenced < total                  # it did not give up either
#       assert all(a.falsified_by for s in deck.slides for a in s.assumptions)
#       assert deck.narrowing is None or deck.narrowing.som.assumption.falsified_by
#
# def test_no_market_fact_means_no_sam():
#     Same run with the MARKET fact removed.
#     Assert deck.narrowing is None, and that some open question asks for the
#     market. A SAM here would be a global figure narrowed by nothing.
```

- [ ] **Step 5: Run the suites**

Run: `uv run pytest -m tier1 && uv run pytest -m tier3`
Expected: all pass.
Run: `uv run pytest -m tier5` — needs real credentials; skip if unavailable and note it.

- [ ] **Step 6: Commit**

```bash
git add src/founder/evals/rubrics.py tests/tier3/test_pitch_groundedness.py tests/tier5/test_pitch_adversarial.py
git commit -m "$(cat <<'EOF'
The test for a deck that looks finished and is not

The adversarial scenario is a thin profile in a market nobody has published
a figure for, and the failure it hunts is a complete, confident, eleven-slide
deck. The pass is a deck that is mostly assumptions and says so.

Both bounds matter. Zero unevidenced slides means it invented evidence;
every slide unevidenced means it gave up rather than researched. The
honest answer is in between and reports where.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
EOF
)"
```

---

## Self-Review

**Spec coverage.** P3.1 → Task 1. P3.2 → Task 1. P3.3 → Task 2. P4.1–P4.3 → Task 3. P5.1 → Task 5. P5.2 → Task 6. P5.3 (Ideation unchanged) → no task, correctly. P6 → Task 4. P7 + P7.1 → Task 7. P8 → Task 8. P9 → Task 8. P10 tier 1 → distributed across Tasks 1–8 as each type lands. P10 tier 3 → Task 9. P10 tier 4 → Task 9. P10 tier 5 → Task 9. P11's build order is Tasks 1–9 in order. No gaps.

**Type consistency.** `Query.params()` (Task 2) is consumed by `market_queries` (Task 5) and `competitor_queries` (Task 6). `Assumption(claim, rests_on, falsified_by, basis)` (Task 3) is constructed by `research._narrowing` (Task 5), `pitch._assumption` (Task 7) and rendered by `deck._assumption` (Task 8) — same field names throughout. `PitchDeck.readiness` returns `(unevidenced, total)` in Task 7 and is unpacked in that order in Tasks 8's renderer, markdown writer, and pipeline. `MarketNarrowing.som.assumption` is reached identically in Task 5, Task 7's `_sizing_block`, and Task 8's `_sizing`.

**Known softness.** Tasks 5, 6, 7, 8 and 9 include test bodies given as docstring specifications rather than finished code, in every case where the test must reuse fakes that already exist in a module the implementer has to read anyway (`test_market_research.py`, `test_competitor.py`, `test_pipeline.py`, `test_pitch.py`). Writing those fakes out again here would fork them, and a forked fake that drifts from the real protocol is the failure `tests/fakes.py` was created to prevent. The docstrings state the exact assertions.

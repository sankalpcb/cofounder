import uuid
from datetime import datetime, timezone

import pytest

from founder.agents.contracts import Direction, Source, Strength
from founder.agents.sourcing import (
    DraftCitation,
    DraftFinding,
    SourcingError,
    context_block,
    gather,
    number_sources,
    resolve,
    verify,
)
from founder.memory.records import FactKind, ProfileFact
from founder.memory.slice import MemorySlice
from founder.memory.store import InMemoryStore
from founder.tools.search import SearchResult

pytestmark = pytest.mark.tier1

BODY = "Dental clinics in the US spend roughly $1,200 per year on practice software."
OTHER = "There are about 200,000 dental clinics operating in the United States."


class FakeSearch:
    def __init__(self, *results: SearchResult):
        self._results = list(results)
        self.queries: list[str] = []

    def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        return self._results


def a_result(url: str = "https://example.com/a", body: str = BODY) -> SearchResult:
    return SearchResult(url=url, title="t", body=body)


def a_source() -> Source:
    return Source(id=uuid.uuid4(), url="https://example.com/a", fetched_at=datetime.now(timezone.utc))


def a_draft_finding(*, source: int = 1, quote: str = "spend roughly $1,200 per year") -> DraftFinding:
    return DraftFinding(
        claim="clinics spend about $1,200 a year",
        citations=[DraftCitation(source=source, quote=quote)],
        direction=Direction.NEUTRAL,
        strength=Strength.SIGNAL,
    )


# -- the schema the model is sent ------------------------------------------


def test_the_strength_field_carries_the_written_rubric():
    # Spec section 9.3 asked for written criteria so agents classify
    # consistently. Criteria the model is not shown are criteria it cannot
    # apply, so they belong in the schema rather than in a comment.
    described = DraftFinding.model_json_schema()["properties"]["strength"]["description"]

    for strength in Strength:
        assert strength.value in described


def test_a_finding_must_cite_something():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        DraftFinding(
            claim="x", citations=[], direction=Direction.NEUTRAL, strength=Strength.SIGNAL
        )


# -- gathering -------------------------------------------------------------


def test_gather_caches_every_result_as_a_source():
    store = InMemoryStore()
    founder = store.ensure_founder("f")

    sources, bodies = gather(
        search=FakeSearch(a_result(), a_result(url="https://example.com/b", body=OTHER)),
        store=store,
        query="dental software",
        founder_id=founder,
        max_results=5,
    )

    assert len(sources) == 2
    assert set(bodies.values()) == {BODY, OTHER}


def test_gather_refuses_when_search_finds_nothing():
    # Nothing found means nothing citable. Prompting anyway invites the model
    # to answer from memory, which is the output the whole design prevents.
    store = InMemoryStore()

    with pytest.raises(SourcingError, match="no sources"):
        gather(
            search=FakeSearch(),
            store=store,
            query="dental software",
            founder_id=store.ensure_founder("f"),
            max_results=5,
        )


def test_gather_passes_the_query_through():
    search = FakeSearch(a_result())
    store = InMemoryStore()

    gather(
        search=search,
        store=store,
        query="pricing for dental software",
        founder_id=store.ensure_founder("f"),
        max_results=3,
    )

    assert search.queries == ["pricing for dental software"]


# -- resolving indices to real ids -----------------------------------------


def test_a_source_index_resolves_to_the_id_of_a_page_this_run_fetched():
    sources = [a_source(), a_source()]

    citation = resolve(DraftCitation(source=2, quote="q"), sources)

    assert citation.source_id == sources[1].id


def test_an_index_past_the_last_source_is_rejected():
    with pytest.raises(SourcingError, match="source 7"):
        resolve(DraftCitation(source=7, quote="q"), [a_source()])


# -- verification ----------------------------------------------------------


def test_a_finding_whose_quote_is_in_its_source_is_kept():
    sources = [a_source()]

    result = verify([a_draft_finding()], sources, {sources[0].id: BODY})
    kept, discarded = result.kept, result.discarded

    assert [f.claim for f in kept] == ["clinics spend about $1,200 a year"]
    assert discarded == []


def test_a_finding_whose_quote_is_absent_is_discarded_not_dropped():
    sources = [a_source()]

    verified = verify(
        [a_draft_finding(quote="spend $9,000 per year")], sources, {sources[0].id: BODY}
    )

    assert verified.kept == []
    assert [f.claim for f in verified.discarded] == ["clinics spend about $1,200 a year"]


def test_a_finding_keeps_only_the_citations_that_check_out():
    sources = [a_source()]
    finding = DraftFinding(
        claim="c",
        citations=[
            DraftCitation(source=1, quote="spend roughly $1,200 per year"),
            DraftCitation(source=1, quote="and rising 40% annually"),
        ],
        direction=Direction.NEUTRAL,
        strength=Strength.SIGNAL,
    )

    verified = verify([finding], sources, {sources[0].id: BODY})
    kept, discarded = verified.kept, verified.discarded

    assert [c.quote for c in kept[0].citations] == ["spend roughly $1,200 per year"]
    assert discarded == []


def test_direction_and_strength_survive_verification():
    sources = [a_source()]
    finding = DraftFinding(
        claim="c",
        citations=[DraftCitation(source=1, quote="spend roughly $1,200 per year")],
        direction=Direction.REFUTES,
        strength=Strength.PROOF,
    )

    kept = verify([finding], sources, {sources[0].id: BODY}).kept

    assert kept[0].direction is Direction.REFUTES
    assert kept[0].strength is Strength.PROOF


# -- prompt assembly -------------------------------------------------------


def test_sources_are_numbered_from_one_with_their_text():
    sources = [a_source(), a_source()]
    bodies = {sources[0].id: BODY, sources[1].id: OTHER}

    numbered = number_sources(sources, bodies)

    assert "[1]" in numbered and "[2]" in numbered
    assert BODY in numbered and OTHER in numbered


def test_an_empty_slice_contributes_no_context_block():
    assert context_block(MemorySlice()) == ""
    assert context_block(None) == ""


def test_a_populated_slice_is_rendered_into_the_context_block():
    fact = ProfileFact(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        kind=FactKind.SKILL,
        value="shipped a payments integration for 200 dental clinics",
        confidence=0.9,
        source="stated_by_founder",
        observed_at=datetime.now(timezone.utc),
    )

    block = context_block(MemorySlice(profile=[fact]))

    assert "200 dental clinics" in block


# -- a citation nobody can resolve ------------------------------------------


def test_a_finding_citing_a_source_number_that_does_not_exist_is_not_fatal():
    # Found by the live tier-5 run. The Critic tolerates a search that returns
    # nothing and argues from the evidence log; the model cited source 1
    # anyway, and resolving it raised, which threw away the whole critique —
    # verdict included — over one bad citation. Losing a `kill` that way is
    # the worst trade this system could make.
    finding = DraftFinding(
        claim="a claim resting on a page nobody fetched",
        citations=[DraftCitation(source=1, quote="anything")],
        direction=Direction.REFUTES,
        strength=Strength.SIGNAL,
    )

    result = verify([finding], [], {})

    assert result.kept == []
    assert result.fabricated == ["a claim resting on a page nobody fetched"]


def test_a_finding_keeps_the_citations_that_do_resolve():
    sources = [a_source()]
    finding = DraftFinding(
        claim="clinics spend money",
        citations=[
            DraftCitation(source=1, quote="spend roughly $1,200 per year"),
            DraftCitation(source=9, quote="from a page that was never fetched"),
        ],
        direction=Direction.NEUTRAL,
        strength=Strength.SIGNAL,
    )

    result = verify([finding], sources, {sources[0].id: BODY})

    assert [f.claim for f in result.kept] == ["clinics spend money"]
    assert len(result.kept[0].citations) == 1
    assert result.fabricated == []


def test_resolving_a_citation_directly_still_raises():
    # verify() forgives, because a bad citation there costs one finding. The
    # direct callers — a market-size input, a competitor entry — cannot
    # forgive: there is no report left to degrade to, and a number resting on
    # a page that does not exist is the failure this design exists to prevent.
    with pytest.raises(SourcingError):
        resolve(DraftCitation(source=7, quote="q"), [a_source()])

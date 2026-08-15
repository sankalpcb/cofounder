"""One contract, both implementations.

The in-memory store exists so specialists are testable without a database. That
only holds if it behaves identically to Postgres, so every test here runs
against both. The Postgres parameter skips when no database is reachable.
"""

import os
import uuid

import pytest

from founder.memory.store import InMemoryStore, MemoryStore, PostgresStore

BODY = "Dental clinics in the US spend roughly $1,200 per year on practice software."


def postgres_store() -> MemoryStore:
    url = os.environ.get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    try:
        store = PostgresStore(url)
        store.ensure_founder("connectivity-check")
    except Exception as exc:  # pragma: no cover - depends on local environment
        pytest.skip(f"postgres unavailable: {exc}")
    return store


@pytest.fixture(
    params=[
        pytest.param(InMemoryStore, marks=pytest.mark.tier1, id="in_memory"),
        pytest.param(postgres_store, marks=pytest.mark.db, id="postgres"),
    ]
)
def store(request) -> MemoryStore:
    return request.param()


@pytest.fixture
def founder(store: MemoryStore) -> uuid.UUID:
    # A distinct handle per test keeps the shared Postgres instance from
    # leaking state between runs.
    return store.ensure_founder(f"test-{uuid.uuid4()}")


def test_a_saved_source_comes_back_with_an_id_and_its_url(store: MemoryStore, founder: uuid.UUID):
    source = store.save_source(founder_id=founder, url="https://example.com/a", title="t", body=BODY)

    assert isinstance(source.id, uuid.UUID)
    assert source.url == "https://example.com/a"


def test_a_saved_body_is_retrievable_verbatim(store: MemoryStore, founder: uuid.UUID):
    # Groundedness compares a citation's quote against this text. Any rewriting
    # here would turn honest citations into apparent fabrications.
    source = store.save_source(founder_id=founder, url="https://example.com/a", title="t", body=BODY)

    assert store.bodies([source.id]) == {source.id: BODY}


def test_saving_the_same_body_twice_returns_the_same_source(store: MemoryStore, founder: uuid.UUID):
    # Re-fetching a page mid-run must not create a second citable identity for
    # the same evidence.
    first = store.save_source(founder_id=founder, url="https://example.com/a", title="t", body=BODY)
    second = store.save_source(founder_id=founder, url="https://example.com/a", title="t", body=BODY)

    assert first.id == second.id


def test_dedup_ignores_formatting_differences_between_fetches(store: MemoryStore, founder: uuid.UUID):
    first = store.save_source(founder_id=founder, url="https://example.com/a", title="t", body=BODY)
    second = store.save_source(founder_id=founder, url="https://example.com/a", title="t", body=f"  {BODY}\n")

    assert first.id == second.id


def test_different_bodies_are_stored_as_different_sources(store: MemoryStore, founder: uuid.UUID):
    first = store.save_source(founder_id=founder, url="https://example.com/a", title="t", body=BODY)
    second = store.save_source(founder_id=founder, url="https://example.com/b", title="t", body="Something else.")

    assert first.id != second.id


def test_two_founders_saving_the_same_page_get_separate_sources(store: MemoryStore):
    # Dedup is per tenant. Sharing rows across founders would leak one
    # founder's research surface into another's.
    one = store.ensure_founder(f"test-{uuid.uuid4()}")
    two = store.ensure_founder(f"test-{uuid.uuid4()}")

    first = store.save_source(founder_id=one, url="https://example.com/a", title="t", body=BODY)
    second = store.save_source(founder_id=two, url="https://example.com/a", title="t", body=BODY)

    assert first.id != second.id


def test_bodies_omits_ids_it_does_not_know(store: MemoryStore, founder: uuid.UUID):
    # The groundedness check reads a missing body as an unverifiable citation,
    # so the store must report absence rather than invent an empty string.
    assert store.bodies([uuid.uuid4()]) == {}


def test_bodies_returns_only_the_requested_sources(store: MemoryStore, founder: uuid.UUID):
    wanted = store.save_source(founder_id=founder, url="https://example.com/a", title="t", body=BODY)
    store.save_source(founder_id=founder, url="https://example.com/b", title="t", body="Unrelated.")

    assert list(store.bodies([wanted.id])) == [wanted.id]


def test_bodies_of_nothing_is_empty(store: MemoryStore, founder: uuid.UUID):
    assert store.bodies([]) == {}


def test_ensuring_the_same_handle_twice_returns_the_same_founder(store: MemoryStore):
    handle = f"test-{uuid.uuid4()}"

    assert store.ensure_founder(handle) == store.ensure_founder(handle)


def test_different_handles_are_different_founders(store: MemoryStore):
    assert store.ensure_founder(f"test-{uuid.uuid4()}") != store.ensure_founder(f"test-{uuid.uuid4()}")

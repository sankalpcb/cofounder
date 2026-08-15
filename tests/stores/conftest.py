"""One contract, both implementations.

The in-memory store exists so specialists are testable without a database.
That only holds if it behaves identically to Postgres, so every test in this
directory runs against both. The Postgres parameter skips when no database is
reachable, which keeps the suite free on every commit without letting the fake
quietly become the only thing anyone tests against.
"""

import os
import uuid

import pytest

from founder.memory.store import InMemoryStore, MemoryStore, PostgresStore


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

"""Persistence for founder memory.

Two implementations behind one protocol. ``PostgresStore`` is what runs;
``InMemoryStore`` exists so specialists and the orchestrator are testable
without a database — the boundary the spec draws in section 3, where
specialists never query storage themselves.

M0 covers founders and sources only. Sources come first because they are what
makes tier-3 groundedness mechanical: a cached body is the thing a citation's
quote is checked against.
"""

import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Protocol

from founder.agents.contracts import Source
from founder.tools.search import content_hash


class MemoryStore(Protocol):
    """The storage surface M0 needs. Widened per store as M1 lands."""

    def ensure_founder(self, handle: str) -> uuid.UUID:
        """Return the founder with ``handle``, creating them if absent."""
        ...

    def save_source(self, *, founder_id: uuid.UUID, url: str, title: str, body: str) -> Source:
        """Cache a fetched page, returning the existing row if already held."""
        ...

    def bodies(self, source_ids: Iterable[uuid.UUID]) -> dict[uuid.UUID, str]:
        """Return cached text for the ids that exist, omitting those that do not."""
        ...


class InMemoryStore:
    """Non-persistent store used by tests and by any run without a database."""

    def __init__(self) -> None:
        self._founders: dict[str, uuid.UUID] = {}
        self._sources: dict[uuid.UUID, str] = {}
        # Dedup is per tenant: two founders researching the same page each get
        # their own citable source rather than sharing one row.
        self._by_hash: dict[tuple[uuid.UUID, str], Source] = {}

    def ensure_founder(self, handle: str) -> uuid.UUID:
        return self._founders.setdefault(handle, uuid.uuid4())

    def save_source(self, *, founder_id: uuid.UUID, url: str, title: str, body: str) -> Source:
        key = (founder_id, content_hash(body))
        existing = self._by_hash.get(key)
        if existing is not None:
            return existing

        source = Source(id=uuid.uuid4(), url=url, fetched_at=datetime.now(timezone.utc))
        self._by_hash[key] = source
        self._sources[source.id] = body
        return source

    def bodies(self, source_ids: Iterable[uuid.UUID]) -> dict[uuid.UUID, str]:
        return {
            source_id: self._sources[source_id]
            for source_id in source_ids
            if source_id in self._sources
        }


class PostgresStore:
    """The real store. Schema lives in ``migrations/001_initial.sql``."""

    def __init__(self, database_url: str) -> None:
        self._url = database_url

    def _connect(self):
        import psycopg

        return psycopg.connect(self._url)

    def ensure_founder(self, handle: str) -> uuid.UUID:
        with self._connect() as conn, conn.cursor() as cur:
            # DO UPDATE rather than DO NOTHING: DO NOTHING returns no row on
            # conflict, which would make an existing founder look absent.
            cur.execute(
                """
                INSERT INTO founders (id, handle) VALUES (%s, %s)
                ON CONFLICT (handle) DO UPDATE SET handle = EXCLUDED.handle
                RETURNING id
                """,
                (uuid.uuid4(), handle),
            )
            return cur.fetchone()[0]

    def save_source(self, *, founder_id: uuid.UUID, url: str, title: str, body: str) -> Source:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO sources (id, founder_id, url, title, body, content_hash)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (founder_id, content_hash) DO UPDATE SET url = sources.url
                RETURNING id, url, fetched_at
                """,
                (uuid.uuid4(), founder_id, url, title, body, content_hash(body)),
            )
            row = cur.fetchone()
            return Source(id=row[0], url=row[1], fetched_at=row[2])

    def bodies(self, source_ids: Iterable[uuid.UUID]) -> dict[uuid.UUID, str]:
        ids = list(source_ids)
        if not ids:
            return {}
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT id, body FROM sources WHERE id = ANY(%s)", (ids,))
            return {row[0]: row[1] for row in cur.fetchall()}

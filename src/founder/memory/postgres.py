"""Founder memory in Postgres. Schema lives in ``migrations/``.

Timestamps are generated in Python rather than by ``now()``. Postgres' ``now()``
is the transaction clock, so a batch written in one transaction would share a
timestamp and "newest first" would stop being an order at all — and the
in-memory store could not reproduce that behaviour even in principle.
"""

import uuid
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone

from founder.agents.contracts import Source
from founder.memory.records import (
    ConversationTurn,
    Decision,
    DeletedCounts,
    Direction,
    EvidenceItem,
    FactKind,
    Idea,
    IdeaStatus,
    ProfileFact,
    Role,
    RuleViolation,
    Signal,
    SignalKind,
    SignalStatus,
    Strength,
)
from founder.memory.text import tokenise
from founder.tools.search import content_hash

_FACT_COLUMNS = "id, founder_id, kind, value, confidence, source, observed_at, stale_after"
_IDEA_COLUMNS = "id, founder_id, title, one_liner, status, kill_reason, created_at"
_EVIDENCE_COLUMNS = (
    "id, founder_id, idea_id, claim, direction, strength, source_id, gathered_by, gathered_at"
)
_DECISION_COLUMNS = "id, founder_id, idea_id, decision, rationale, made_at, revisit_after"
_TURN_COLUMNS = "id, founder_id, role, agent, body, created_at"
_SIGNAL_COLUMNS = (
    "id, founder_id, kind, summary, source_id, content_hash, fit_score, status, "
    "detected_at, surfaced_at"
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _fact(row) -> ProfileFact:
    keys = ("id", "founder_id", "kind", "value", "confidence", "source", "observed_at", "stale_after")
    return ProfileFact(**dict(zip(keys, row)))


def _idea(row) -> Idea:
    keys = ("id", "founder_id", "title", "one_liner", "status", "kill_reason", "created_at")
    return Idea(**dict(zip(keys, row)))


def _evidence(row) -> EvidenceItem:
    keys = (
        "id", "founder_id", "idea_id", "claim", "direction", "strength",
        "source_id", "gathered_by", "gathered_at",
    )
    return EvidenceItem(**dict(zip(keys, row)))


def _decision(row) -> Decision:
    keys = ("id", "founder_id", "idea_id", "decision", "rationale", "made_at", "revisit_after")
    return Decision(**dict(zip(keys, row)))


def _turn(row) -> ConversationTurn:
    keys = ("id", "founder_id", "role", "agent", "body", "created_at")
    return ConversationTurn(**dict(zip(keys, row)))


def _signal(row) -> Signal:
    keys = (
        "id", "founder_id", "kind", "summary", "source_id", "content_hash",
        "fit_score", "status", "detected_at", "surfaced_at",
    )
    return Signal(**dict(zip(keys, row)))


class PostgresStore:
    """The real store. Every write is an append; nothing here updates a fact."""

    def __init__(self, database_url: str) -> None:
        self._url = database_url

    def _connect(self):
        import psycopg

        return psycopg.connect(self._url)

    @staticmethod
    def _rules(operation):
        """Run ``operation``, reporting a CHECK violation as a RuleViolation.

        The constraints in the migration are the same rules the record types
        state; which layer catches a given write is an implementation detail
        the caller should not have to know.
        """
        import psycopg

        try:
            return operation()
        except psycopg.errors.CheckViolation as exc:
            raise RuleViolation(str(exc)) from exc

    # -- founders and sources ----------------------------------------------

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

    #: Every table that hangs off a founder, counted before the cascade takes
    #: them. Only the counting needs this list — the deleting is one statement
    #: against `founders`, so a table added later is removed correctly whether
    #: or not anybody remembers to add it here.
    _OWNED_TABLES = (
        ("facts", "profile_facts"),
        ("turns", "conversations"),
        ("ideas", "ideas"),
        ("evidence", "evidence"),
        ("decisions", "decisions"),
        ("signals", "signals"),
        ("sources", "sources"),
    )

    @staticmethod
    def _count_owned(cur, founder_id: uuid.UUID) -> DeletedCounts:
        counts: dict[str, int] = {}
        for field, table in PostgresStore._OWNED_TABLES:
            # The table name is from the tuple above, never from a caller.
            cur.execute(
                f"SELECT count(*) FROM {table} WHERE founder_id = %s",  # noqa: S608
                (founder_id,),
            )
            counts[field] = cur.fetchone()[0]
        return DeletedCounts(**counts)

    def memory_counts(self, founder_id: uuid.UUID) -> DeletedCounts:
        with self._connect() as conn, conn.cursor() as cur:
            return self._count_owned(cur, founder_id)

    def delete_founder(self, founder_id: uuid.UUID) -> DeletedCounts:
        with self._connect() as conn, conn.cursor() as cur:
            # Counted in the same transaction as the delete, so what is
            # reported is what was removed rather than what a second look
            # happened to find.
            counts = self._count_owned(cur, founder_id)

            # One statement. Every other table references founders with
            # ON DELETE CASCADE, and a hand-written list of deletes is a list
            # that goes stale the next time a table is added.
            cur.execute("DELETE FROM founders WHERE id = %s", (founder_id,))

        return counts

    # -- profile facts ------------------------------------------------------

    def save_profile_fact(
        self,
        *,
        founder_id: uuid.UUID,
        kind: FactKind,
        value: str,
        confidence: float,
        source: str,
        observed_at: datetime | None = None,
        stale_after: datetime | None = None,
    ) -> ProfileFact:
        return self._rules(
            lambda: self._insert_profile_fact(
                founder_id=founder_id,
                kind=kind,
                value=value,
                confidence=confidence,
                source=source,
                observed_at=observed_at,
                stale_after=stale_after,
            )
        )

    def _insert_profile_fact(
        self,
        *,
        founder_id: uuid.UUID,
        kind: FactKind,
        value: str,
        confidence: float,
        source: str,
        observed_at: datetime | None,
        stale_after: datetime | None,
    ) -> ProfileFact:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO profile_facts
                    (id, founder_id, kind, value, confidence, source, observed_at, stale_after)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING {_FACT_COLUMNS}
                """,
                (
                    uuid.uuid4(),
                    founder_id,
                    FactKind(kind).value,
                    value,
                    confidence,
                    source,
                    observed_at or _now(),
                    stale_after,
                ),
            )
            return _fact(cur.fetchone())

    def profile_facts(
        self,
        founder_id: uuid.UUID,
        *,
        kinds: Sequence[FactKind] | None = None,
        include_stale: bool = False,
        now: datetime | None = None,
    ) -> list[ProfileFact]:
        clauses = ["founder_id = %s"]
        params: list = [founder_id]
        if kinds:
            clauses.append("kind = ANY(%s)")
            params.append([FactKind(kind).value for kind in kinds])
        if not include_stale:
            clauses.append("(stale_after IS NULL OR stale_after > %s)")
            params.append(now or _now())

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {_FACT_COLUMNS} FROM profile_facts WHERE {' AND '.join(clauses)}"
                " ORDER BY observed_at DESC, id DESC",
                params,
            )
            return [_fact(row) for row in cur.fetchall()]

    # -- ideas --------------------------------------------------------------

    def save_idea(
        self,
        *,
        founder_id: uuid.UUID,
        title: str,
        one_liner: str,
        status: IdeaStatus = IdeaStatus.EXPLORING,
    ) -> Idea:
        with self._connect() as conn, conn.cursor() as cur:
            # The unique index is on lower(title), so the conflict target is
            # spelled the same way. DO UPDATE, not DO NOTHING, so a repeat
            # returns the idea rather than nothing.
            cur.execute(
                f"""
                INSERT INTO ideas (id, founder_id, title, one_liner, status, created_at)
                VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (founder_id, lower(title))
                DO UPDATE SET title = ideas.title
                RETURNING {_IDEA_COLUMNS}
                """,
                (uuid.uuid4(), founder_id, title, one_liner, IdeaStatus(status).value, _now()),
            )
            return _idea(cur.fetchone())

    def set_idea_status(
        self, *, idea_id: uuid.UUID, status: IdeaStatus, kill_reason: str | None = None
    ) -> Idea:
        return self._rules(
            lambda: self._update_idea_status(
                idea_id=idea_id, status=status, kill_reason=kill_reason
            )
        )

    def _update_idea_status(
        self, *, idea_id: uuid.UUID, status: IdeaStatus, kill_reason: str | None
    ) -> Idea:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                UPDATE ideas SET status = %s, kill_reason = %s
                WHERE id = %s
                RETURNING {_IDEA_COLUMNS}
                """,
                (IdeaStatus(status).value, kill_reason, idea_id),
            )
            row = cur.fetchone()
            if row is None:
                raise KeyError(f"no idea with id {idea_id}")
            return _idea(row)

    def ideas(
        self, founder_id: uuid.UUID, *, statuses: Sequence[IdeaStatus] | None = None
    ) -> list[Idea]:
        clauses = ["founder_id = %s"]
        params: list = [founder_id]
        if statuses:
            clauses.append("status = ANY(%s)")
            params.append([IdeaStatus(status).value for status in statuses])

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {_IDEA_COLUMNS} FROM ideas WHERE {' AND '.join(clauses)}"
                " ORDER BY created_at DESC, id DESC",
                params,
            )
            return [_idea(row) for row in cur.fetchall()]

    def idea(self, idea_id: uuid.UUID) -> Idea | None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(f"SELECT {_IDEA_COLUMNS} FROM ideas WHERE id = %s", (idea_id,))
            row = cur.fetchone()
            return _idea(row) if row else None

    # -- evidence -----------------------------------------------------------

    def save_evidence(
        self,
        *,
        founder_id: uuid.UUID,
        idea_id: uuid.UUID,
        claim: str,
        direction: Direction,
        strength: Strength,
        gathered_by: str,
        source_id: uuid.UUID | None = None,
    ) -> EvidenceItem:
        import psycopg

        try:
            with self._connect() as conn, conn.cursor() as cur:
                cur.execute(
                    f"""
                    INSERT INTO evidence
                        (id, founder_id, idea_id, claim, direction, strength,
                         source_id, gathered_by, gathered_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    RETURNING {_EVIDENCE_COLUMNS}
                    """,
                    (
                        uuid.uuid4(),
                        founder_id,
                        idea_id,
                        claim,
                        Direction(direction).value,
                        Strength(strength).value,
                        source_id,
                        gathered_by,
                        _now(),
                    ),
                )
                return _evidence(cur.fetchone())
        except psycopg.errors.ForeignKeyViolation as exc:
            # Evidence about an idea that does not exist is a caller bug, and
            # both stores must report it the same way.
            raise KeyError(f"no idea with id {idea_id}") from exc

    def evidence(self, idea_id: uuid.UUID) -> list[EvidenceItem]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {_EVIDENCE_COLUMNS} FROM evidence WHERE idea_id = %s"
                " ORDER BY gathered_at DESC, id DESC",
                (idea_id,),
            )
            return [_evidence(row) for row in cur.fetchall()]

    # -- decisions ----------------------------------------------------------

    def save_decision(
        self,
        *,
        founder_id: uuid.UUID,
        decision: str,
        rationale: str,
        idea_id: uuid.UUID | None = None,
        revisit_after: datetime | None = None,
    ) -> Decision:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO decisions
                    (id, founder_id, idea_id, decision, rationale, made_at, revisit_after)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING {_DECISION_COLUMNS}
                """,
                (uuid.uuid4(), founder_id, idea_id, decision, rationale, _now(), revisit_after),
            )
            return _decision(cur.fetchone())

    def decisions(
        self, founder_id: uuid.UUID, *, due_before: datetime | None = None
    ) -> list[Decision]:
        clauses = ["founder_id = %s"]
        params: list = [founder_id]
        if due_before is not None:
            clauses.append("revisit_after IS NOT NULL AND revisit_after <= %s")
            params.append(due_before)

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {_DECISION_COLUMNS} FROM decisions WHERE {' AND '.join(clauses)}"
                " ORDER BY made_at DESC, id DESC",
                params,
            )
            return [_decision(row) for row in cur.fetchall()]

    # -- conversations ------------------------------------------------------

    def append_turn(
        self, *, founder_id: uuid.UUID, role: Role, body: str, agent: str | None = None
    ) -> ConversationTurn:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO conversations (id, founder_id, role, agent, body, created_at)
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING {_TURN_COLUMNS}
                """,
                (uuid.uuid4(), founder_id, Role(role).value, agent, body, _now()),
            )
            return _turn(cur.fetchone())

    def turns(self, founder_id: uuid.UUID, *, limit: int = 20) -> list[ConversationTurn]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {_TURN_COLUMNS} FROM conversations WHERE founder_id = %s"
                " ORDER BY created_at DESC, id DESC LIMIT %s",
                (founder_id, limit),
            )
            return [_turn(row) for row in cur.fetchall()]

    def questions_asked(self, founder_id: uuid.UUID, *, agent: str) -> set[str]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT DISTINCT body FROM conversations"
                " WHERE founder_id = %s AND agent = %s AND role = 'agent'",
                (founder_id, agent),
            )
            return {row[0] for row in cur.fetchall()}

    def search_turns(
        self, founder_id: uuid.UUID, query: str, *, limit: int = 10
    ) -> list[ConversationTurn]:
        terms = tokenise(query)
        if not terms:
            return []

        # Tokens are alphanumeric by construction, so this cannot carry
        # anything into to_tsquery that is not a lexeme. Joined with OR
        # because recall is the job here: a fragment sharing one strong term
        # with the task is worth surfacing.
        tsquery = " | ".join(terms)

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {_TURN_COLUMNS}
                FROM conversations
                WHERE founder_id = %s AND search @@ to_tsquery('english', %s)
                ORDER BY ts_rank(search, to_tsquery('english', %s)) DESC, created_at DESC
                LIMIT %s
                """,
                (founder_id, tsquery, tsquery, limit),
            )
            return [_turn(row) for row in cur.fetchall()]

    # -- signals ------------------------------------------------------------

    def save_signal(
        self,
        *,
        founder_id: uuid.UUID,
        kind: SignalKind,
        summary: str,
        content_hash: str,
        fit_score: float,
        status: SignalStatus = SignalStatus.DETECTED,
        source_id: uuid.UUID | None = None,
    ) -> Signal:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO signals
                    (id, founder_id, kind, summary, source_id, content_hash,
                     fit_score, status, detected_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (founder_id, content_hash)
                DO UPDATE SET summary = signals.summary
                RETURNING {_SIGNAL_COLUMNS}
                """,
                (
                    uuid.uuid4(),
                    founder_id,
                    SignalKind(kind).value,
                    summary,
                    source_id,
                    content_hash,
                    fit_score,
                    SignalStatus(status).value,
                    _now(),
                ),
            )
            return _signal(cur.fetchone())

    def signals(
        self, founder_id: uuid.UUID, *, statuses: Sequence[SignalStatus] | None = None
    ) -> list[Signal]:
        clauses = ["founder_id = %s"]
        params: list = [founder_id]
        if statuses:
            clauses.append("status = ANY(%s)")
            params.append([SignalStatus(status).value for status in statuses])

        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {_SIGNAL_COLUMNS} FROM signals WHERE {' AND '.join(clauses)}"
                " ORDER BY detected_at DESC, id DESC",
                params,
            )
            return [_signal(row) for row in cur.fetchall()]

    def mark_signal_surfaced(self, signal_id: uuid.UUID, *, at: datetime | None = None) -> Signal:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                UPDATE signals SET status = %s, surfaced_at = %s
                WHERE id = %s
                RETURNING {_SIGNAL_COLUMNS}
                """,
                (SignalStatus.SURFACED.value, at or _now(), signal_id),
            )
            row = cur.fetchone()
            if row is None:
                raise KeyError(f"no signal with id {signal_id}")
            return _signal(row)

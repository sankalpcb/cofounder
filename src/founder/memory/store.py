"""The storage surface, and one contract two implementations must both meet.

``PostgresStore`` is what runs. ``InMemoryStore`` exists so specialists and the
orchestrator are testable without a database — the boundary the spec draws in
section 3, where specialists never query storage themselves. The two are kept
honest by one test suite that runs against both, so the fake cannot drift into
being kinder than the real thing.

Reads here are deliberately plain: they filter and order, they do not rank.
Ranking lives in ``memory/retrieval.py`` so it is tuned in one place rather
than seven, and so it can be tested without a database at all.
"""

import uuid
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Protocol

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
    Signal,
    SignalKind,
    SignalStatus,
    Strength,
)


class MemoryStore(Protocol):
    """Every store founder memory has. Spec section 3."""

    # -- founders and sources (M0) -----------------------------------------

    def ensure_founder(self, handle: str) -> uuid.UUID:
        """Return the founder with ``handle``, creating them if absent."""
        ...

    def save_source(self, *, founder_id: uuid.UUID, url: str, title: str, body: str) -> Source:
        """Cache a fetched page, returning the existing row if already held."""
        ...

    def bodies(self, source_ids: Iterable[uuid.UUID]) -> dict[uuid.UUID, str]:
        """Return cached text for the ids that exist, omitting those that do not."""
        ...

    def memory_counts(self, founder_id: uuid.UUID) -> DeletedCounts:
        """How much this founder has stored, without touching any of it.

        What `reset` shows before it asks permission. A confirmation that
        cannot say what is at stake is a confirmation nobody reads.
        """
        ...

    def delete_founder(self, founder_id: uuid.UUID) -> DeletedCounts:
        """Remove a founder and everything that hangs off them, reporting the count.

        Everything, not the interview's output alone: a founder starting over
        who keeps their ideas keeps ideas argued for by a profile that no
        longer exists. Deleting a founder who is already gone is not an error
        and reports zeros, so a script may call it without checking first.
        """
        ...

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
        """Append a fact. Never an update.

        Anti-rot rule 3: contradictions do not overwrite. Both rows survive,
        retrieval prefers the newest, and the conflict is surfaced to the
        founder rather than resolved behind their back.
        """
        ...

    def profile_facts(
        self,
        founder_id: uuid.UUID,
        *,
        kinds: Sequence[FactKind] | None = None,
        include_stale: bool = False,
        now: datetime | None = None,
    ) -> list[ProfileFact]:
        """Facts for a founder, newest first, expired ones dropped by default."""
        ...

    # -- ideas --------------------------------------------------------------

    def save_idea(
        self,
        *,
        founder_id: uuid.UUID,
        title: str,
        one_liner: str,
        status: IdeaStatus = IdeaStatus.EXPLORING,
    ) -> Idea:
        """Record an idea. Titles are unique per founder, so this is idempotent."""
        ...

    def set_idea_status(
        self, *, idea_id: uuid.UUID, status: IdeaStatus, kill_reason: str | None = None
    ) -> Idea:
        """Move an idea's status. Killing without a reason is refused."""
        ...

    def ideas(
        self, founder_id: uuid.UUID, *, statuses: Sequence[IdeaStatus] | None = None
    ) -> list[Idea]:
        """Ideas for a founder, newest first."""
        ...

    def idea(self, idea_id: uuid.UUID) -> Idea | None:
        ...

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
        ...

    def evidence(self, idea_id: uuid.UUID) -> list[EvidenceItem]:
        """Evidence for one idea, newest first."""
        ...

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
        ...

    def decisions(
        self, founder_id: uuid.UUID, *, due_before: datetime | None = None
    ) -> list[Decision]:
        """Decisions newest first; with ``due_before``, only those now expired."""
        ...

    # -- conversations ------------------------------------------------------

    def append_turn(
        self, *, founder_id: uuid.UUID, role: Role, body: str, agent: str | None = None
    ) -> ConversationTurn:
        ...

    def turns(self, founder_id: uuid.UUID, *, limit: int = 20) -> list[ConversationTurn]:
        """The most recent turns, newest first."""
        ...

    def questions_asked(self, founder_id: uuid.UUID, *, agent: str) -> set[str]:
        """Every question ``agent`` has put to this founder and had answered.

        What lets an abandoned interview be resumed without a second place to
        record how far it got. The transcript already knows: onboarding writes
        its turn after an answer arrives, so a question in here is a question
        that was answered, and one that is not is one still owed.
        """
        ...

    def search_turns(
        self, founder_id: uuid.UUID, query: str, *, limit: int = 10
    ) -> list[ConversationTurn]:
        """Turns matching ``query``, best match first.

        Lexical today. The semantic leg lands when an embedder exists; this
        signature does not change when it does, because callers already treat
        the result as "what recall found", not "what matched these words".
        """
        ...

    # -- signals (written by the scheduled Signal Scout run) ----------------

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
        """Record a detected signal, returning the existing row on a dedup hit."""
        ...

    def signals(
        self, founder_id: uuid.UUID, *, statuses: Sequence[SignalStatus] | None = None
    ) -> list[Signal]:
        ...

    def mark_signal_surfaced(self, signal_id: uuid.UUID, *, at: datetime | None = None) -> Signal:
        ...


# Imported at the bottom so both implementations can import the records and
# the protocol above without a cycle. Re-exported because every call site
# reaches for a store, not for a storage backend.
from founder.memory.inmemory import InMemoryStore  # noqa: E402
from founder.memory.postgres import PostgresStore  # noqa: E402

__all__ = ["InMemoryStore", "MemoryStore", "PostgresStore"]

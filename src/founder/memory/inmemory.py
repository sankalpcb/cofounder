"""Founder memory without a database.

This is not a stub. Specialists are meant to be testable against a
hand-written memory slice with no Postgres anywhere, and that only means
anything if the fake enforces what the real store enforces — dedup, kill
reasons, staleness, tenant isolation. Every rule here has a counterpart in
``postgres.py`` and a test that runs against both.
"""

import itertools
import uuid
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone

from pydantic import ValidationError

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


def _now() -> datetime:
    return datetime.now(timezone.utc)


class InMemoryStore:
    """Non-persistent store used by tests and by any run without a database."""

    def __init__(self) -> None:
        self._founders: dict[str, uuid.UUID] = {}
        self._sources: dict[uuid.UUID, str] = {}
        # Dedup is per tenant: two founders researching the same page each get
        # their own citable source rather than sharing one row.
        self._by_hash: dict[tuple[uuid.UUID, str], Source] = {}
        self._facts: list[ProfileFact] = []
        self._ideas: list[Idea] = []
        self._evidence: list[EvidenceItem] = []
        self._decisions: list[Decision] = []
        self._turns: list[ConversationTurn] = []
        self._signals: list[Signal] = []
        # Insertion order breaks ties between rows written in the same
        # microsecond, so "newest first" is a total order rather than a
        # coin flip that makes a test flaky once a month.
        self._sequence = itertools.count()
        self._order: dict[uuid.UUID, int] = {}

    # -- founders and sources ----------------------------------------------

    def ensure_founder(self, handle: str) -> uuid.UUID:
        return self._founders.setdefault(handle, uuid.uuid4())

    def save_source(self, *, founder_id: uuid.UUID, url: str, title: str, body: str) -> Source:
        key = (founder_id, content_hash(body))
        existing = self._by_hash.get(key)
        if existing is not None:
            return existing

        source = Source(id=uuid.uuid4(), url=url, fetched_at=_now())
        self._by_hash[key] = source
        self._sources[source.id] = body
        return source

    def bodies(self, source_ids: Iterable[uuid.UUID]) -> dict[uuid.UUID, str]:
        return {
            source_id: self._sources[source_id]
            for source_id in source_ids
            if source_id in self._sources
        }

    def _owned_lists(self) -> tuple[list, ...]:
        """The row lists a founder owns, in ``DeletedCounts`` field order."""
        return (
            self._facts,
            self._turns,
            self._ideas,
            self._evidence,
            self._decisions,
            self._signals,
        )

    def memory_counts(self, founder_id: uuid.UUID) -> DeletedCounts:
        # Scoped on ``founder_id`` directly rather than reached through the
        # idea that owns a row, because that is the property worth holding: a
        # scope taken from the wrong column takes a stranger's memory with it
        # and nothing in the output says so.
        return DeletedCounts(
            *(
                sum(1 for row in rows if row.founder_id == founder_id)
                for rows in self._owned_lists()
            ),
            sources=sum(1 for key in self._by_hash if key[0] == founder_id),
        )

    def delete_founder(self, founder_id: uuid.UUID) -> DeletedCounts:
        """The cascade Postgres gets from its foreign keys, written out."""
        counts = self.memory_counts(founder_id)

        for rows in self._owned_lists():
            rows[:] = [row for row in rows if row.founder_id != founder_id]

        for key in [key for key in self._by_hash if key[0] == founder_id]:
            self._sources.pop(self._by_hash.pop(key).id, None)

        # The handle goes last and gets a new id next time it is used. Handing
        # back the old id would hand back memory the founder asked to be rid of.
        for handle, known in list(self._founders.items()):
            if known == founder_id:
                del self._founders[handle]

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
        try:
            fact = ProfileFact(
                id=uuid.uuid4(),
                founder_id=founder_id,
                kind=kind,
                value=value,
                confidence=confidence,
                source=source,
                observed_at=observed_at or _now(),
                stale_after=stale_after,
            )
        except ValidationError as exc:
            # Postgres refuses this with a CHECK constraint; both stores must
            # refuse it the same way.
            raise RuleViolation(str(exc)) from exc
        self._remember(fact.id)
        self._facts.append(fact)
        return fact

    def profile_facts(
        self,
        founder_id: uuid.UUID,
        *,
        kinds: Sequence[FactKind] | None = None,
        include_stale: bool = False,
        now: datetime | None = None,
    ) -> list[ProfileFact]:
        at = now or _now()
        wanted = set(kinds) if kinds else None
        found = [
            fact
            for fact in self._facts
            if fact.founder_id == founder_id
            and (wanted is None or fact.kind in wanted)
            and (include_stale or not fact.is_stale(at))
        ]
        return self._newest_first(found, key=lambda fact: fact.observed_at)

    # -- ideas --------------------------------------------------------------

    def save_idea(
        self,
        *,
        founder_id: uuid.UUID,
        title: str,
        one_liner: str,
        status: IdeaStatus = IdeaStatus.EXPLORING,
    ) -> Idea:
        existing = self._idea_by_title(founder_id, title)
        if existing is not None:
            return existing

        idea = Idea(
            id=uuid.uuid4(),
            founder_id=founder_id,
            title=title,
            one_liner=one_liner,
            status=status,
            created_at=_now(),
        )
        self._remember(idea.id)
        self._ideas.append(idea)
        return idea

    def set_idea_status(
        self, *, idea_id: uuid.UUID, status: IdeaStatus, kill_reason: str | None = None
    ) -> Idea:
        for index, idea in enumerate(self._ideas):
            if idea.id != idea_id:
                continue
            # Constructing the replacement runs the same validator the
            # database CHECK enforces, so killing without a reason fails here
            # exactly as it would there.
            updated = idea.model_copy(update={"status": status, "kill_reason": kill_reason})
            try:
                Idea.model_validate(updated.model_dump())
            except ValidationError as exc:
                raise RuleViolation(str(exc)) from exc
            self._ideas[index] = updated
            return updated
        raise KeyError(f"no idea with id {idea_id}")

    def ideas(
        self, founder_id: uuid.UUID, *, statuses: Sequence[IdeaStatus] | None = None
    ) -> list[Idea]:
        wanted = set(statuses) if statuses else None
        found = [
            idea
            for idea in self._ideas
            if idea.founder_id == founder_id and (wanted is None or idea.status in wanted)
        ]
        return self._newest_first(found, key=lambda idea: idea.created_at)

    def idea(self, idea_id: uuid.UUID) -> Idea | None:
        return next((idea for idea in self._ideas if idea.id == idea_id), None)

    def _idea_by_title(self, founder_id: uuid.UUID, title: str) -> Idea | None:
        return next(
            (
                idea
                for idea in self._ideas
                if idea.founder_id == founder_id and idea.title.lower() == title.lower()
            ),
            None,
        )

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
        if self.idea(idea_id) is None:
            raise KeyError(f"no idea with id {idea_id}")

        item = EvidenceItem(
            id=uuid.uuid4(),
            founder_id=founder_id,
            idea_id=idea_id,
            claim=claim,
            direction=direction,
            strength=strength,
            source_id=source_id,
            gathered_by=gathered_by,
            gathered_at=_now(),
        )
        self._remember(item.id)
        self._evidence.append(item)
        return item

    def evidence(self, idea_id: uuid.UUID) -> list[EvidenceItem]:
        found = [item for item in self._evidence if item.idea_id == idea_id]
        return self._newest_first(found, key=lambda item: item.gathered_at)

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
        record = Decision(
            id=uuid.uuid4(),
            founder_id=founder_id,
            idea_id=idea_id,
            decision=decision,
            rationale=rationale,
            made_at=_now(),
            revisit_after=revisit_after,
        )
        self._remember(record.id)
        self._decisions.append(record)
        return record

    def decisions(
        self, founder_id: uuid.UUID, *, due_before: datetime | None = None
    ) -> list[Decision]:
        found = [
            record
            for record in self._decisions
            if record.founder_id == founder_id
            and (
                due_before is None
                or (record.revisit_after is not None and record.revisit_after <= due_before)
            )
        ]
        return self._newest_first(found, key=lambda record: record.made_at)

    # -- conversations ------------------------------------------------------

    def append_turn(
        self, *, founder_id: uuid.UUID, role: Role, body: str, agent: str | None = None
    ) -> ConversationTurn:
        turn = ConversationTurn(
            id=uuid.uuid4(),
            founder_id=founder_id,
            role=role,
            agent=agent,
            body=body,
            created_at=_now(),
        )
        self._remember(turn.id)
        self._turns.append(turn)
        return turn

    def turns(self, founder_id: uuid.UUID, *, limit: int = 20) -> list[ConversationTurn]:
        found = [turn for turn in self._turns if turn.founder_id == founder_id]
        return self._newest_first(found, key=lambda turn: turn.created_at)[:limit]

    def questions_asked(self, founder_id: uuid.UUID, *, agent: str) -> set[str]:
        return {
            turn.body
            for turn in self._turns
            if turn.founder_id == founder_id and turn.role is Role.AGENT and turn.agent == agent
        }

    def search_turns(
        self, founder_id: uuid.UUID, query: str, *, limit: int = 10
    ) -> list[ConversationTurn]:
        terms = set(tokenise(query))
        if not terms:
            return []

        scored = [
            (len(terms & set(tokenise(turn.body))), self._order[turn.id], turn)
            for turn in self._turns
            if turn.founder_id == founder_id
        ]
        matches = [entry for entry in scored if entry[0] > 0]
        # More matching terms first, then most recent. Postgres ranks the same
        # way; it stems words and this does not, which is why the contract
        # tests use terms whose stem is the word.
        matches.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        return [turn for _, _, turn in matches[:limit]]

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
        existing = next(
            (
                signal
                for signal in self._signals
                if signal.founder_id == founder_id and signal.content_hash == content_hash
            ),
            None,
        )
        if existing is not None:
            return existing

        signal = Signal(
            id=uuid.uuid4(),
            founder_id=founder_id,
            kind=kind,
            summary=summary,
            source_id=source_id,
            content_hash=content_hash,
            fit_score=fit_score,
            status=status,
            detected_at=_now(),
        )
        self._remember(signal.id)
        self._signals.append(signal)
        return signal

    def signals(
        self, founder_id: uuid.UUID, *, statuses: Sequence[SignalStatus] | None = None
    ) -> list[Signal]:
        wanted = set(statuses) if statuses else None
        found = [
            signal
            for signal in self._signals
            if signal.founder_id == founder_id and (wanted is None or signal.status in wanted)
        ]
        return self._newest_first(found, key=lambda signal: signal.detected_at)

    def mark_signal_surfaced(self, signal_id: uuid.UUID, *, at: datetime | None = None) -> Signal:
        for index, signal in enumerate(self._signals):
            if signal.id != signal_id:
                continue
            updated = signal.model_copy(
                update={"status": SignalStatus.SURFACED, "surfaced_at": at or _now()}
            )
            self._signals[index] = updated
            return updated
        raise KeyError(f"no signal with id {signal_id}")

    # -- ordering -----------------------------------------------------------

    def _remember(self, row_id: uuid.UUID) -> None:
        self._order[row_id] = next(self._sequence)

    def _newest_first(self, rows: list, key) -> list:
        return sorted(rows, key=lambda row: (key(row), self._order[row.id]), reverse=True)

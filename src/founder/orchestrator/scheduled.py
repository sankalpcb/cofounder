"""The scheduled run. Spec section 4.7: Signal Scout is triggered by a clock.

Every other entry point exists because a founder asked something. This one
runs whether or not anybody is thinking about the business that week, which is
the entire argument for the agent: "why now" is the core of a good idea, and
most windows open while you are looking elsewhere.

Two orchestrator responsibilities live here, following the same boundary
``pipeline.py`` draws:

- **What the specialist is allowed to know.** The scout is stateless. What has
  already been seen and how much of the week's ceiling is left are memory, so
  they are worked out here and passed in.
- **What is worth remembering.** Every detected event is written down,
  surfaced or not. Storing the buried ones is not bookkeeping — it is what
  makes the dedup work at all, and a signal suppressed for a weak fit last
  week is the same signal this week.

Nothing here decides that a window is worth acting on, and nothing here
proposes an idea. Spec section 4.7 hands that to Ideation on purpose: the
scout finds the window, and one ideation engine converts it.
"""

import uuid
from collections.abc import Set
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol

from founder.agents.contracts import WEEKLY_SIGNAL_CEILING
from founder.agents.scout import Detected, ScoutResult
from founder.memory.records import SignalStatus
from founder.memory.slice import MemorySlice, SliceLimits, assemble
from founder.models.embeddings import Embedder
from founder.telemetry import NullTracer, Tracer

#: What the memory slice is ranked against. Not a question the founder asked —
#: there isn't one — so it names the shape of the work instead, which ranks the
#: profile by recency and confidence rather than by an accidental topic.
SWEEP_TASK = "change events and opportunity windows"

#: Pages to pull per change-event query. Low by default: the sweep asks seven
#: questions, so this multiplies, and the cheap tier reads every page it gets.
DEFAULT_PER_QUERY = 4

#: The ceiling's window. Seven days from the moment of the run rather than a
#: calendar week, so a Monday cron and a Sunday cron are governed alike.
CEILING_WINDOW = timedelta(days=7)


class Scout(Protocol):
    def scan(
        self,
        *,
        founder_id: uuid.UUID,
        memory: MemorySlice,
        seen: Set[str],
        remaining: int,
        per_query: int,
    ) -> ScoutResult: ...


@dataclass(frozen=True)
class ScheduledResult:
    """What the run found, and what the store now holds because of it."""

    result: ScoutResult
    memory: MemorySlice
    #: How much of the week's ceiling was left when the scout was called. A
    #: silent week reads very differently at 3 than at 0.
    remaining: int
    stored: int = 0

    @property
    def surfaced(self) -> int:
        return len(self.result.digest.signals)


class ScoutRun:
    """Sweep for windows on a schedule, and write down everything found."""

    def __init__(
        self,
        *,
        scout: Scout,
        store,
        per_query: int = DEFAULT_PER_QUERY,
        limits: SliceLimits = SliceLimits(),
        embedder: Embedder | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self._scout = scout
        self._store = store
        self._per_query = per_query
        self._limits = limits
        self._embedder = embedder
        self._tracer = tracer or NullTracer()

    def run(
        self, *, founder_id: uuid.UUID, now: datetime | None = None
    ) -> ScheduledResult:
        at = now or datetime.now(timezone.utc)

        with self._tracer.run(
            "scout sweep",
            user_id=str(founder_id),
            # A sweep has no idea to belong to. The day it swept is what groups
            # it with the re-run that follows when something looked wrong.
            session_id=at.date().isoformat(),
        ) as run:
            known = self._store.signals(founder_id)
            remaining = WEEKLY_SIGNAL_CEILING - sum(
                1
                for signal in known
                if signal.surfaced_at is not None and signal.surfaced_at > at - CEILING_WINDOW
            )

            with self._tracer.step("assemble slice"):
                memory = assemble(
                    self._store,
                    founder_id=founder_id,
                    task=SWEEP_TASK,
                    now=at,
                    limits=self._limits,
                    embedder=self._embedder,
                )

            with self._tracer.step("scan", input={"remaining": max(remaining, 0)}) as step:
                result = self._scout.scan(
                    founder_id=founder_id,
                    memory=memory,
                    seen={signal.content_hash for signal in known},
                    remaining=max(remaining, 0),
                    per_query=self._per_query,
                )
                step.update(output={"detected": len(result.detected)})

            with self._tracer.step("record signals") as step:
                stored = self._record(founder_id, result, at)
                step.update(output={"stored": stored})

            # A sweep that surfaced nothing because it found nothing and one
            # that surfaced nothing because the ceiling was spent are different
            # runs, and both numbers are needed to tell them apart.
            run.update(
                output={
                    "detected": len(result.detected),
                    "surfaced": sum(1 for event in result.detected if event.surfaced),
                    "remaining": max(remaining, 0),
                }
            )

        return ScheduledResult(
            result=result,
            memory=memory,
            remaining=max(remaining, 0),
            stored=stored,
        )

    def _record(self, founder_id: uuid.UUID, result: ScoutResult, at: datetime) -> int:
        """Write every detected event down, surfaced or buried.

        ``save_signal`` is idempotent on the content hash, so an event found on
        two pages in one sweep writes one row. Marking a signal surfaced is a
        separate step from storing it because those are separate facts: the
        system knowing about a window and the founder having been shown it are
        not the same thing, and only the second one uses up the ceiling.
        """
        for event in result.detected:
            self._write(founder_id, event, at)
        return len(result.detected)

    def _write(self, founder_id: uuid.UUID, event: Detected, at: datetime) -> None:
        stored = self._store.save_signal(
            founder_id=founder_id,
            kind=event.kind,
            summary=event.summary,
            content_hash=event.content_hash,
            fit_score=event.fit_score,
            status=SignalStatus.DETECTED if event.surfaced else SignalStatus.SUPPRESSED,
            source_id=event.source_id,
        )
        if event.surfaced:
            self._store.mark_signal_surfaced(stored.id, at=at)

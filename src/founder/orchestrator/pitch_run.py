"""Research → compete → plan → assemble, for one kept idea. Spec P8.

The ordering makes the same argument ``pipeline.py`` makes: the slice is
re-assembled before Pitch runs, so the deck is composed from what this run just
learned rather than from an evidence log that predates it. A Pitch that ran on
the opening slice would be arguing for the idea using only what was already
known about it, which is the one thing a research run is supposed to change.

Nothing here acts on its own conclusions. A deck is written and a decision is
recorded; no idea is killed, no status is changed, no fact is rewritten.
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

#: A deck rests on the market as it stood on the day. Same reasoning as
#: ``pipeline.VERDICT_REVISIT_DAYS``, and deliberately the same number: two
#: different horizons for "when is this stale" would be two answers to one
#: question.
DECK_REVISIT_DAYS = 30

#: Who gathered what, for the evidence log. The specialists' own names, so a
#: founder reading the log later can tell which agent to blame.
RESEARCH_NAME = "market_research"
COMPETITOR_NAME = "competitor"


@dataclass(frozen=True)
class PitchRunResult:
    idea: Idea
    pitch: PitchResult
    #: What the deck was actually composed from. Returned rather than
    #: discarded: it is the only way to check the re-assembly did anything.
    memory_at_assembly: MemorySlice
    evidence_written: int = 0

    @property
    def readiness(self) -> tuple[int, int]:
        return self.pitch.deck.readiness


class PitchRun:
    """Gather, file, then argue. Spec P8."""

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

            with self._tracer.step("research", input={"topic": idea.one_liner}) as step:
                research = self._researcher.research(
                    topic=idea.one_liner,
                    founder_id=founder_id,
                    max_results=max_results,
                    memory=before,
                )
                step.update(output={"findings": len(research.dossier.findings)})

            written = self._file(
                founder_id, idea, research.dossier.findings, RESEARCH_NAME
            )

            with self._tracer.step("compete", input={"idea": idea.one_liner}) as step:
                competition = self._competitor.map_competition(
                    idea=idea.one_liner,
                    founder_id=founder_id,
                    memory=before,
                    max_results=max_results,
                )
                step.update(output={"competitors": len(competition.map.competitors)})

            written += self._file(
                founder_id, idea, competition.map.findings, COMPETITOR_NAME
            )

            with self._tracer.step("plan"):
                execution = self._executor.plan(
                    idea=idea, founder_id=founder_id, memory=before
                )

            # Re-assembled, not reused. Without this the deck is composed from
            # an evidence log that predates everything the run just did — the
            # same line, for the same reason, as pipeline.py's second slice.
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

    def _slice(self, founder_id: uuid.UUID, idea: Idea, at: datetime) -> MemorySlice:
        return assemble(
            self._store,
            founder_id=founder_id,
            task=idea.one_liner,
            active_idea_id=idea.id,
            now=at,
            limits=self._limits,
            embedder=self._embedder,
        )

    def _file(self, founder_id: uuid.UUID, idea: Idea, findings, gathered_by: str) -> int:
        """File verified findings as evidence for the idea they were gathered on.

        Only findings whose quotes survived verification reach a report, so
        evidence inherits that guarantee rather than restating it.
        """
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

    def _record(
        self, founder_id: uuid.UUID, idea: Idea, pitch: PitchResult, at: datetime
    ) -> None:
        """Write down what was assembled, and how much of it was evidence.

        The readiness count goes into the rationale rather than only into the
        output. A founder reading their decisions log six weeks later should
        see that the deck was four-elevenths guesswork on the day, not just
        that a deck happened.
        """
        unevidenced, total = pitch.deck.readiness
        self._store.save_decision(
            founder_id=founder_id,
            idea_id=idea.id,
            decision=f"{PITCH_NAME}: assembled a deck for {idea.title}",
            rationale=f"{unevidenced} of {total} slides carried no verified evidence.",
            revisit_after=at + timedelta(days=DECK_REVISIT_DAYS),
        )
        self._store.append_turn(
            founder_id=founder_id,
            role=Role.AGENT,
            body=(
                f"Assembled a pitch for {idea.title}: {unevidenced} of {total} slides "
                f"carried no verified evidence."
            ),
            agent=PITCH_NAME,
        )

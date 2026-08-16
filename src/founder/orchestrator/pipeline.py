"""Idea → research → critique, in one run.

This is M2's done-when (spec section 7), and the ordering is the whole point.
Research gathers findings and the orchestrator files them as evidence; only
then is the Critic assembled a slice, so it argues against **what was just
learned** rather than against the bare idea. A Critic that ran in parallel
with research would be reviewing an empty evidence log every time, and would
have nothing to be right or wrong about.

Two orchestrator responsibilities live here rather than in either agent,
following the boundary section 3 draws:

- **What is worth remembering.** Specialists are stateless and do not decide
  this. Verified findings become evidence rows; the verdict becomes a
  decision with a date to revisit it.
- **Whether to act on a verdict.** Nothing here kills an idea. A `kill` is
  recorded and reported, and the founder runs `founder idea kill` themselves.
  An agent that retired someone's idea on its own authority would be wrong
  about that once, and once is enough.

No graph library. The spec's stack (section 2) names LangGraph for durable
checkpointing across long research runs; this pipeline is three sequential
steps over a store that is already durable, so a graph runtime would add a
dependency to every test without buying anything yet.

M3 and M4 were both named as the moment that changes, and neither was. The
scheduled run in ``scheduled.py`` is the longest thing the system does — a
seven-query sweep with a cheap read per page — and it is still linear, and it
already resumes in the only sense that matters: every detected signal is
written down, so a crashed sweep re-runs without re-surfacing what it already
showed. The case for a graph runtime arrives with fan-out or a step worth
resuming mid-way, and it is confined to these two modules when it does.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol

from founder.agents.contracts import Direction, Strength, Verdict
from founder.agents.critic import AGENT_NAME as CRITIC_NAME
from founder.agents.critic import CritiqueResult
from founder.agents.research import ResearchResult
from founder.memory.records import Idea, Role
from founder.memory.slice import MemorySlice, SliceLimits, assemble
from founder.models.embeddings import Embedder
from founder.orchestrator.session import AGENT_NAME as RESEARCH_NAME
from founder.telemetry import NullTracer, Tracer

#: How long a verdict stands before it is worth asking again. A critique rests
#: on the evidence available on the day, and evidence is exactly what changes.
VERDICT_REVISIT_DAYS = 30


class Researcher(Protocol):
    def research(self, *, topic: str, founder_id: uuid.UUID, max_results: int, memory): ...


class Criticiser(Protocol):
    def critique(
        self, *, idea: Idea, founder_id: uuid.UUID, memory: MemorySlice, max_results: int
    ) -> CritiqueResult: ...


@dataclass(frozen=True)
class IdeaRunResult:
    """Everything the run produced, and what it knew at each step.

    Both slices are returned because the difference between them *is* the
    result: ``before`` is what the system knew when it started, and
    ``at_critique`` is what it had learned by the time it argued with itself.
    A founder who cannot see that difference cannot tell whether the critique
    engaged with the research or ignored it.
    """

    idea: Idea
    research: ResearchResult
    critique: CritiqueResult
    memory_before: MemorySlice
    memory_at_critique: MemorySlice
    evidence_written: int = 0

    @property
    def verdict(self) -> Verdict:
        return self.critique.critique.verdict


class IdeaRun:
    """Research an idea, then argue against what the research found."""

    def __init__(
        self,
        *,
        researcher: Researcher,
        critic: Criticiser,
        store,
        limits: SliceLimits = SliceLimits(),
        embedder: Embedder | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self._researcher = researcher
        self._critic = critic
        self._store = store
        self._limits = limits
        self._embedder = embedder
        self._tracer = tracer or NullTracer()

    def run(
        self,
        *,
        founder_id: uuid.UUID,
        title: str,
        one_liner: str,
        max_results: int = 8,
        now: datetime | None = None,
    ) -> IdeaRunResult:
        at = now or datetime.now(timezone.utc)
        # Saved before the trace opens, because the idea's id is what files the
        # trace under the idea. A second run six weeks later then lands beside
        # this one rather than somewhere unrelated, which is the comparison
        # VERDICT_REVISIT_DAYS exists to invite.
        idea = self._store.save_idea(founder_id=founder_id, title=title, one_liner=one_liner)

        with self._tracer.run(
            "idea run",
            input={"title": title, "one_liner": one_liner},
            user_id=str(founder_id),
            session_id=str(idea.id),
        ) as run:
            # Assembled before the request is recorded, so the run does not
            # recall the question it was just asked and report it back as
            # memory.
            with self._tracer.step("assemble slice", metadata={"when": "before"}):
                before = self._slice(founder_id, one_liner, idea.id, at)
            self._store.append_turn(
                founder_id=founder_id, role=Role.FOUNDER, body=f"{title}: {one_liner}"
            )

            with self._tracer.step("research", input={"topic": one_liner}) as step:
                research = self._researcher.research(
                    topic=one_liner,
                    founder_id=founder_id,
                    max_results=max_results,
                    memory=before,
                )
                step.update(output={"findings": len(research.dossier.findings)})

            with self._tracer.step("file evidence") as step:
                written = self._file_evidence(founder_id, idea, research)
                step.update(output={"evidence_written": written})

            # Re-assembled, not reused. This is the line that makes the
            # critique about the research: without it the Critic reads an
            # evidence log that predates everything the run just did.
            with self._tracer.step("assemble slice", metadata={"when": "at critique"}):
                at_critique = self._slice(founder_id, one_liner, idea.id, at)

            with self._tracer.step("critique") as step:
                critique = self._critic.critique(
                    idea=idea,
                    founder_id=founder_id,
                    memory=at_critique,
                    max_results=max_results,
                )
                step.update(output={"verdict": critique.critique.verdict.value})

            with self._tracer.step("record verdict"):
                self._record_verdict(founder_id, idea, critique, at)

            run.update(
                output={
                    "verdict": critique.critique.verdict.value,
                    "evidence_written": written,
                }
            )

        return IdeaRunResult(
            idea=idea,
            research=research,
            critique=critique,
            memory_before=before,
            memory_at_critique=at_critique,
            evidence_written=written,
        )

    def _slice(
        self, founder_id: uuid.UUID, task: str, idea_id: uuid.UUID, at: datetime
    ) -> MemorySlice:
        return assemble(
            self._store,
            founder_id=founder_id,
            task=task,
            active_idea_id=idea_id,
            now=at,
            limits=self._limits,
            embedder=self._embedder,
        )

    def _file_evidence(self, founder_id: uuid.UUID, idea: Idea, research: ResearchResult) -> int:
        """File verified findings as evidence for the idea they were gathered on.

        Only findings whose quotes survived source verification reach the
        dossier, so evidence inherits that guarantee rather than restating it.
        """
        for finding in research.dossier.findings:
            self._store.save_evidence(
                founder_id=founder_id,
                idea_id=idea.id,
                claim=finding.claim,
                direction=finding.direction or Direction.NEUTRAL,
                strength=finding.strength or Strength.SIGNAL,
                gathered_by=RESEARCH_NAME,
                source_id=finding.citations[0].source_id if finding.citations else None,
            )
        return len(research.dossier.findings)

    def _record_verdict(
        self, founder_id: uuid.UUID, idea: Idea, result: CritiqueResult, at: datetime
    ) -> None:
        """Write the verdict down, with a date to revisit it.

        Stored as a decision rather than applied as one. Nothing here changes
        the idea's status: a `kill` is the Critic's argument, and acting on it
        is the founder's call.
        """
        critique = result.critique
        self._store.save_decision(
            founder_id=founder_id,
            idea_id=idea.id,
            decision=f"{CRITIC_NAME} verdict: {critique.verdict.value}",
            rationale=(
                f"{'; '.join(critique.fatal_flaws)}. "
                f"Would change with: {critique.what_would_change_my_mind}"
            ),
            revisit_after=at + timedelta(days=VERDICT_REVISIT_DAYS),
        )
        self._store.append_turn(
            founder_id=founder_id,
            role=Role.AGENT,
            body=_digest(idea, result),
            agent=CRITIC_NAME,
        )


def _digest(idea: Idea, result: CritiqueResult) -> str:
    """A short record of what the critique concluded, for a later session.

    The verdict and the flaw, not the whole critique. What a founder needs six
    weeks later is "we looked at this and it came back pivot, because of the
    switching cost" — the rest is still in the decisions log.
    """
    critique = result.critique
    parts = [
        f"Critiqued {idea.title}: {critique.verdict.value}.",
        f"Weighed {result.score.describe()}.",
        f"Chief flaw: {critique.fatal_flaws[0]}",
    ]
    if result.verdict_outruns_evidence:
        parts.append("(verdict was not backed by proof-strength evidence)")
    return " ".join(parts)

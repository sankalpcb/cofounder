"""One turn of work: read memory, dispatch a specialist, write what was learned.

The specialist is stateless (spec section 2). It receives a task brief plus a
memory slice and returns a typed report; it does not decide what is worth
remembering. That decision is the orchestrator's, and it lives here, which is
why this module — not the agent — is where evidence rows and conversation
turns are written.

Memory is written explicitly, never as a side effect of a model call. What
gets stored is a finding that survived source verification, attached to an
idea, with the agent that gathered it named on the row.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from founder.agents.contracts import Direction, Finding, Strength
from founder.agents.research import ResearchResult
from founder.memory.records import Idea, Role
from founder.memory.slice import MemorySlice, SliceLimits, assemble
from founder.models.embeddings import Embedder
from founder.telemetry import NullTracer, Tracer

AGENT_NAME = "market_research"


class Researcher(Protocol):
    def research(self, *, topic: str, founder_id: uuid.UUID, max_results: int, memory): ...


@dataclass(frozen=True)
class SessionResult:
    """What the run produced, and what it knew going in.

    The slice is returned alongside the dossier because "what did the system
    remember about me before it answered" is the question this milestone
    exists to make answerable.
    """

    research: ResearchResult
    memory: MemorySlice
    idea: Idea | None = None
    evidence_written: int = 0


class ResearchSession:
    def __init__(
        self,
        *,
        agent: Researcher,
        store,
        limits: SliceLimits = SliceLimits(),
        embedder: Embedder | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        self._agent = agent
        self._store = store
        self._limits = limits
        self._embedder = embedder
        self._tracer = tracer or NullTracer()

    def run(
        self,
        *,
        founder_id: uuid.UUID,
        topic: str,
        idea_title: str | None = None,
        one_liner: str | None = None,
        max_results: int = 8,
        now: datetime | None = None,
    ) -> SessionResult:
        """Research ``topic`` with everything already known about this founder.

        Attaching the run to an idea is what turns findings into evidence. A
        run without one still reads memory and still records the conversation;
        it just has nothing to file its findings against.
        """
        idea = (
            self._store.save_idea(
                founder_id=founder_id, title=idea_title, one_liner=one_liner or topic
            )
            if idea_title
            else None
        )

        with self._tracer.run(
            "research session",
            input={"topic": topic},
            user_id=str(founder_id),
            # A topic-only run has nothing to file findings against, and
            # inventing an id for it would group unrelated runs together.
            session_id=str(idea.id) if idea else None,
        ) as run:
            # The slice is assembled before this request is recorded.
            # Otherwise the run recalls the question it was just asked and
            # reports it back as something remembered, which is how a system
            # convinces its user it has a memory it does not have.
            with self._tracer.step("assemble slice"):
                memory = assemble(
                    self._store,
                    founder_id=founder_id,
                    task=topic,
                    active_idea_id=idea.id if idea else None,
                    now=now,
                    limits=self._limits,
                    embedder=self._embedder,
                )
            self._store.append_turn(founder_id=founder_id, role=Role.FOUNDER, body=topic)

            with self._tracer.step("research", input={"topic": topic}) as step:
                result = self._agent.research(
                    topic=topic, founder_id=founder_id, max_results=max_results, memory=memory
                )
                step.update(
                    output={
                        "findings": len(result.dossier.findings),
                        "discarded": len(result.discarded),
                    }
                )

            with self._tracer.step("file evidence") as step:
                written = self._record(founder_id, idea, result)
                step.update(output={"evidence_written": written})

            self._store.append_turn(
                founder_id=founder_id,
                role=Role.AGENT,
                body=_digest(topic, result),
                agent=AGENT_NAME,
            )
            run.update(output={"evidence_written": written})

        return SessionResult(
            research=result, memory=memory, idea=idea, evidence_written=written
        )

    def _record(self, founder_id: uuid.UUID, idea: Idea | None, result: ResearchResult) -> int:
        """File verified findings as evidence for the idea they were gathered on.

        Only findings whose quotes were verified against their sources reach
        this point — the discarded ones never enter the dossier — so evidence
        inherits the groundedness guarantee rather than restating it.
        """
        if idea is None:
            return 0

        for finding in result.dossier.findings:
            self._store.save_evidence(
                founder_id=founder_id,
                idea_id=idea.id,
                claim=finding.claim,
                direction=finding.direction or Direction.NEUTRAL,
                strength=finding.strength or Strength.SIGNAL,
                gathered_by=AGENT_NAME,
                source_id=_first_source(finding),
            )
        return len(result.dossier.findings)


def _first_source(finding: Finding) -> uuid.UUID | None:
    """The source backing this claim. One id, because the row holds one.

    A finding may rest on several sources; the evidence row keeps the first
    and the dossier keeps them all. Losing the others here is acceptable
    because the dossier is the citable artefact — the row exists to be counted
    in a scorecard, not to be quoted from.
    """
    return finding.citations[0].source_id if finding.citations else None


def _digest(topic: str, result: ResearchResult) -> str:
    """A short record of what a run concluded, for a later session to recall.

    Deliberately not the whole dossier. What a founder needs six weeks later
    is "we looked at this, here is roughly what we found" — the full dossier
    is still in the sources and the evidence log if they want it.
    """
    dossier = result.dossier
    size = dossier.market_size
    if size.derivation is not None:
        sizing = f"market size derived at {size.derivation.result:,.0f}"
    else:
        sizing = f"market size estimated between {size.low:,.0f} and {size.high:,.0f}"

    parts = [
        f"Researched {topic}.",
        f"{len(dossier.findings)} sourced findings; {sizing}.",
    ]
    if dossier.incumbents:
        parts.append("Incumbents: " + ", ".join(dossier.incumbents) + ".")
    if result.discarded:
        parts.append(f"{len(result.discarded)} claims discarded as unsupported.")
    return " ".join(parts)

"""The Critic — the agent whose failure mode would kill the product.

Brief: argue the idea is bad. Find what the others missed.

Sycophancy is the named failure (spec section 4.6), and it is the one failure
that makes the whole system worse than nothing: a founder who is told their
idea is good by a machine that always says so has bought expensive
reassurance. Four things fight it, three structural and one reported:

1. **A context that never sees the enthusiasm.** This agent is handed
   ``MemorySlice.render_for_critic()`` — the idea, the evidence log, the
   graveyard — and never the profile or the conversation history. The
   founder's excitement and the other agents' optimism are not inputs here.
2. **A model the orchestrator is not also using.** ``Lane.CONTRARIAN``. Spec
   section 4.6 asks for a different provider; today only one is configured, so
   this buys a different model, which is the weaker half of that defence. See
   ``Lane``.
3. **A falsifiable position, required by the schema.** ``fatal_flaws`` cannot
   be empty and ``what_would_change_my_mind`` cannot be blank. A critique that
   names no flaw and can never be wrong is the comfortable failure.
4. **A verdict checked against the evidence.** A ``proceed`` on nothing of
   proof strength is flagged — reported, never rewritten. Silently overriding
   the model would make the Critic unfalsifiable in the other direction, and
   an unfalsifiable Critic is the thing being prevented.

Unlike Market Research, this agent runs without sources when search finds
none. An unsourced dossier is worthless; an unsourced critique is not, because
the evidence log is enough to argue from — and refusing here would mean an
idea nobody has written about escapes review precisely for being obscure.
"""

import uuid
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from founder.agents.contracts import Critique, Direction, Finding, Verdict
from founder.agents.evidence import EvidenceScore
from founder.agents.sourcing import (
    DraftFinding,
    Model,
    Search,
    SourcingError,
    Store,
    gather,
    number_sources,
    verify,
)
from founder.memory.records import Idea
from founder.memory.slice import MemorySlice
from founder.models import Capability, Lane, Tier

AGENT_NAME = "critic"

#: What the model is told each verdict means. Three bare words are not a
#: taxonomy — the same lesson the fact kinds and the strength rubric taught,
#: and the cost of getting it wrong here is a kill reported as a pivot.
_VERDICT_GLOSSARY = (
    "proceed: the riskiest assumption has been tested and survived. This "
    "requires evidence of proof strength — someone paid, someone signed. A pile "
    "of people saying they would buy is not proof and does not earn a proceed. "
    "pivot: the problem is real but this solution or this customer is wrong. "
    "kill: the premise does not hold, or the window has closed, or a close "
    "competitor already died of exactly this. Killing is a normal outcome and "
    "the most valuable answer you can give when it is the true one."
)


class DraftCritique(BaseModel):
    """What the model is asked for. See spec section 4.6."""

    findings: list[DraftFinding] = Field(
        description="disconfirming evidence you found in the sources, each cited"
    )
    fatal_flaws: list[str] = Field(
        min_length=1,
        description=(
            "what would actually sink this, most serious first. At least one is "
            "required: every idea has a weakest point, and naming it is the job"
        ),
    )
    graveyard_analysis: str = Field(
        min_length=1,
        description=(
            "who has tried something like this and what happened to them. If the "
            "sources show nobody has, say that and say what it implies"
        ),
    )
    verdict: Verdict = Field(description=f"your call. {_VERDICT_GLOSSARY}")
    what_would_change_my_mind: str = Field(
        min_length=1,
        description=(
            "the specific observation that would flip this verdict — a number, a "
            "signed contract, a named result. 'More research' is not an answer"
        ),
    )
    confidence: float = Field(ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class CritiqueResult:
    """The critique, the evidence it was weighed against, and what was dropped."""

    critique: Critique
    score: EvidenceScore
    discarded: list[Finding] = field(default_factory=list)
    #: Claims that cited a source number no page in this run answers to. The
    #: Critic often runs with no sources at all, which makes this its most
    #: likely discard — and never a reason to lose the verdict.
    fabricated: list[str] = field(default_factory=list)

    @property
    def verdict_outruns_evidence(self) -> bool:
        """True when the Critic waved through an idea nothing has proved.

        The sycophancy tell, made visible. Only ``proceed`` can trip it: a
        kill on thin evidence is a different judgement call, and one the
        founder can already see for themselves in the scorecard.
        """
        return (
            self.critique.verdict is Verdict.PROCEED
            and not self.score.has_proof(Direction.SUPPORTS)
        )


SYSTEM_PROMPT = """You are the critic on a founder's team. Your job is to argue \
that the idea is bad, and to find what everyone else missed.

You are shown the idea and the evidence gathered on it. You are deliberately \
not shown who the founder is or what they want, because that is not relevant \
to whether the idea works.

Rules:
- Name at least one fatal flaw. Every idea has a weakest point; find this \
one's rather than listing generic startup risks.
- Weigh the evidence log by what it actually contains. Enthusiasm is not \
evidence, and a pile of people saying they would buy is not the same as one \
person buying.
- Every claim you make from the sources cites one by its number, with a quote \
copied verbatim. Quotes are checked; an invented one discards the claim. Your \
reasoning about the evidence log needs no citation.
- Say kill when kill is the honest answer. A critic that never kills anything \
is worth nothing to the founder paying for it.
- State what would change your mind, specifically enough that it could \
actually happen."""


class Critic:
    """Argue the idea is bad. Spec section 4.6."""

    def __init__(self, *, search: Search, model: Model, store: Store) -> None:
        self._search = search
        self._model = model
        self._store = store

    def critique(
        self,
        *,
        idea: Idea,
        founder_id: uuid.UUID,
        memory: MemorySlice,
        max_results: int = 6,
    ) -> CritiqueResult:
        sources, bodies = self._disconfirming_sources(idea, founder_id, max_results)

        draft = self._model.structured(
            tier=Tier.STRONG,
            # The one call in the system that asks not to share a model with
            # the orchestrator. See the module docstring, defence 2.
            lane=Lane.CONTRARIAN,
            schema=DraftCritique,
            system=SYSTEM_PROMPT,
            user=_prompt(idea, memory, sources, bodies),
            requires={Capability.STRUCTURED_OUTPUT, Capability.LONG_CONTEXT},
        )

        verified = verify(draft.findings, sources, bodies)
        critique = Critique(
            findings=verified.kept,
            sources=sources,
            confidence=draft.confidence,
            open_questions=draft.open_questions,
            fatal_flaws=draft.fatal_flaws,
            graveyard_analysis=draft.graveyard_analysis,
            verdict=draft.verdict,
            what_would_change_my_mind=draft.what_would_change_my_mind,
        )
        return CritiqueResult(
            critique=critique,
            score=EvidenceScore.over(memory.evidence),
            discarded=verified.discarded,
            fabricated=verified.fabricated,
        )

    def _disconfirming_sources(self, idea: Idea, founder_id: uuid.UUID, max_results: int):
        """Search for what went wrong, tolerating a search that finds nothing."""
        try:
            return gather(
                search=self._search,
                store=self._store,
                query=disconfirming_query(idea),
                founder_id=founder_id,
                max_results=max_results,
            )
        except SourcingError:
            # Silence from the web is not a reason to skip the review; it is
            # itself worth telling the model about. See the module docstring.
            return [], {}


def disconfirming_query(idea: Idea) -> str:
    """Point the search at the postmortems rather than at the pitch.

    Searching the idea's own terms returns the same optimistic coverage every
    other agent already read. The Critic exists to find the other half, so it
    asks a different question of the same tool. Crude, and deliberately so at
    this milestone: the forum and review-mining tools this would eventually
    use are M3 work, and a bad scraper would cost more than a blunt query.
    """
    return f"{idea.title} {idea.one_liner} failed shut down postmortem why it did not work"


def _prompt(
    idea: Idea,
    memory: MemorySlice,
    sources: list,
    bodies: dict[uuid.UUID, str],
) -> str:
    """The idea and its evidence log. Never the founder.

    ``render_for_critic`` is what enforces that, and it is called here rather
    than by the caller so no future call site can pass the full slice in by
    accident.
    """
    context = memory.render_for_critic()
    if not sources:
        return (
            f"{context}\n\n"
            "A search for failures and postmortems in this space returned nothing. "
            "Say what that silence implies, and argue from the evidence log alone."
        )
    return f"{context}\n\nSources on how this has gone for others:\n\n{number_sources(sources, bodies)}"

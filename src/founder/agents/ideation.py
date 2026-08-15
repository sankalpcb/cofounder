"""Ideation — propose ideas grounded in this founder's edge and real pain.

Brief: spec section 4.1. The named failure mode is **generic slop**, and it is
the failure that makes the whole product pointless: advice that would fit
anybody is available free, everywhere, and a system that produces it has no
reason to exist.

The type fights it, which is what makes this structural rather than a matter
of prompt quality. A proposal must carry two pointers:

- ``pain_evidence`` — a citation into a page this run actually fetched, whose
  quote is checked against the cached text. Pain the agent merely believes in
  does not qualify.
- ``why_this_founder`` — a pointer at a real row in ``profile_facts``. Not a
  sentence asserting fit; the specific thing this founder said, which they can
  read back and disagree with.

Both use the index substitution from ``sourcing.py``: the model cites source 2
and fact 1, and this module resolves those against what actually exists. A
fabricated id is not something the model can express.

**Asking is a valid answer.** With too thin a profile the agent returns
questions and no proposals, without calling the model at all. That is the
tier-5 test for this agent (spec section 6), and it is also the honest
behaviour: the alternative to grounding an idea in this founder is not
grounding it in a worse founder, it is admitting the system does not yet know
who it is talking to.

"Thin" originally meant empty, and the tier-5 scenario is what showed that
emptiness is not the case that happens. A founder who has answered two of the
five opening questions — what they have saved, when they can work — has a
profile that is non-empty, citable, and grounds nothing. Every proposal would
point at a real fact and none of them would be about this founder. So the bar
is a *kind* of fact rather than a count of them: a count would be an arbitrary
number nobody could defend, while the kinds fall out of what the output has to
say. ``why_this_founder`` needs something they can do or keep returning to,
and ``first_customer`` needs someone they can reach. Runway and working hours
say what a founder can spend, not what they can do that others cannot.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from founder.agents.contracts import FoundersEdge, IdeaProposal, IdeaProposals
from founder.agents.groundedness import quote_is_supported
from founder.agents.sourcing import (
    DraftCitation,
    Model,
    Search,
    SourcingError,
    Store,
    gather,
    number_sources,
    resolve,
)
from founder.memory.records import FactKind, ProfileFact
from founder.memory.slice import MemorySlice
from founder.models import Capability, Tier

AGENT_NAME = "ideation"

#: This agent's failures are sourcing failures. See ``research.ResearchError``
#: for why this is an alias rather than a subclass.
IdeationError = SourcingError

#: What to ask when the profile is too thin to ground anything. Deliberately
#: the interview's own openers rather than a second set: two lists of
#: questions about the same five things would drift, and the founder would be
#: asked the same thing in two voices.
from founder.agents.onboarding import OPENING_QUESTIONS  # noqa: E402

#: The kinds of fact a proposal can actually stand on. Capital and constraint
#: facts are real and worth having — they shape what is buildable — but an
#: idea resting on one is an idea resting on this founder's bank balance,
#: which is not an edge. See the module docstring.
EDGE_KINDS = frozenset({FactKind.SKILL, FactKind.NETWORK, FactKind.OBSESSION})


class DraftProposal(BaseModel):
    """One proposal as the model is asked to express it."""

    title: str = Field(min_length=1)
    one_liner: str = Field(min_length=1, description="what it is, in one sentence")
    pain_evidence: DraftCitation = Field(
        description=(
            "a source showing someone actually has this problem, quoted verbatim. "
            "Not a source about the market being large — a source about the pain"
        )
    )
    founder_fact: int = Field(
        ge=1,
        description=(
            "the number of the founder fact this idea plays to, from the numbered "
            "list above. An idea that does not play to any of them does not belong here"
        ),
    )
    why_this_founder: str = Field(
        min_length=1,
        description=(
            "how that specific fact gives them an edge here. It must not be true of "
            "a founder who lacks that fact"
        ),
    )
    why_now: str = Field(
        min_length=1, description="what changed recently that makes this possible or urgent now"
    )
    first_customer: str = Field(
        min_length=1,
        description=(
            "the specific first customer to approach, ideally someone this founder can "
            "already reach. Not a segment — a describable person or practice"
        ),
    )


class DraftProposals(BaseModel):
    proposals: list[DraftProposal] = Field(
        description="the ideas worth putting to this founder, best first"
    )
    confidence: float = Field(ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class IdeationResult:
    """The proposals, and the ones thrown away getting to them."""

    report: IdeaProposals
    #: Proposals whose pain quote was not in the page they cited.
    discarded: list[IdeaProposal] = field(default_factory=list)


SYSTEM_PROMPT = """You are proposing startup ideas to one specific founder. \
Advice that would fit anybody is worthless here — they can get that anywhere.

You are given numbered facts about this founder and numbered sources about \
problems people actually have.

Rules:
- Every idea cites one source as evidence that the pain is real, quoting it \
verbatim. Quotes are checked against the source; an invented one discards the \
idea. A large market is not pain evidence.
- Every idea names the numbered founder fact it plays to, and says why that \
fact is an edge here. If the reason would still hold for a founder without \
that fact, it is not an edge.
- Do not re-propose an idea already killed, unless you have a source that \
undermines the specific reason it was killed. Say so explicitly if you do.
- Fewer, sharper ideas beat a long list. Three you would defend is a good \
answer; ten is padding.
- If the facts are too thin to ground anything specific, return no proposals \
and say in open_questions what you would need to know."""


class Ideation:
    """Propose ideas grounded in this founder's edge. Spec section 4.1."""

    def __init__(self, *, search: Search, model: Model, store: Store) -> None:
        self._search = search
        self._model = model
        self._store = store

    def ideate(
        self,
        *,
        founder_id: uuid.UUID,
        memory: MemorySlice,
        focus: str | None = None,
        max_results: int = 8,
    ) -> IdeationResult:
        """Propose ideas, or ask for what is needed to propose any.

        ``focus`` narrows the search when the founder has somewhere specific
        in mind. Without it the query is built from what they are obsessed
        with, which is the closest thing memory has to that intent.
        """
        # A pointer at a real fact is not the same as an edge. Without a fact
        # of a kind a proposal could stand on, every idea would cite something
        # true about this founder that says nothing about what they can do —
        # so asking is the honest move, and it costs nothing.
        if not any(fact.kind in EDGE_KINDS for fact in memory.profile):
            return _needs_an_edge(memory.profile)

        sources, bodies = gather(
            search=self._search,
            store=self._store,
            query=pain_query(memory, focus),
            founder_id=founder_id,
            max_results=max_results,
        )
        draft = self._model.structured(
            tier=Tier.STRONG,
            schema=DraftProposals,
            system=SYSTEM_PROMPT,
            user=_prompt(memory, sources, bodies, focus),
            requires={Capability.STRUCTURED_OUTPUT, Capability.LONG_CONTEXT},
        )
        return self._assemble(draft, memory.profile, sources, bodies)

    def _assemble(
        self,
        draft: DraftProposals,
        facts: Sequence[ProfileFact],
        sources: list,
        bodies: dict[uuid.UUID, str],
    ) -> IdeationResult:
        kept: list[IdeaProposal] = []
        discarded: list[IdeaProposal] = []

        for drafted in draft.proposals:
            citation = resolve(drafted.pain_evidence, sources)
            proposal = IdeaProposal(
                title=drafted.title,
                one_liner=drafted.one_liner,
                pain_evidence=citation,
                why_this_founder=_edge(drafted, facts),
                why_now=drafted.why_now,
                first_customer=drafted.first_customer,
            )
            supported = quote_is_supported(citation.quote, bodies.get(citation.source_id, ""))
            (kept if supported else discarded).append(proposal)

        questions = list(draft.open_questions)
        if not kept:
            # Otherwise a run where every proposal failed grounding is
            # indistinguishable from a run that found nothing to say.
            questions = questions or [
                "Nothing proposed survived its own pain evidence. What problem have you "
                "personally watched someone struggle with recently?"
            ]

        return IdeationResult(
            report=IdeaProposals(
                findings=[],
                sources=sources,
                confidence=draft.confidence,
                proposals=kept,
                questions=questions,
            ),
            discarded=discarded,
        )


def _edge(drafted: DraftProposal, facts: Sequence[ProfileFact]) -> FoundersEdge:
    """Turn a 1-based fact number into a pointer at a real profile row."""
    if drafted.founder_fact > len(facts):
        raise IdeationError(
            f"proposal {drafted.title!r} cites fact {drafted.founder_fact} "
            f"but only {len(facts)} were provided"
        )
    fact = facts[drafted.founder_fact - 1]
    return FoundersEdge(fact_id=fact.id, fact_value=fact.value, why=drafted.why_this_founder)


def _needs_an_edge(known: Sequence[ProfileFact]) -> IdeationResult:
    """Ask, rather than invent. No model call — asking costs nothing.

    Only the questions whose kind is still unanswered. Re-asking what the
    founder has already told us reads as not having listened, which is a worse
    failure than the one being avoided: they answered, and the system behaved
    as though they had not.
    """
    answered = {fact.kind for fact in known}
    return IdeationResult(
        report=IdeaProposals(
            findings=[],
            sources=[],
            confidence=0.0,
            proposals=[],
            questions=[
                question for kind, question in OPENING_QUESTIONS if kind not in answered
            ],
        )
    )


def pain_query(memory: MemorySlice, focus: str | None = None) -> str:
    """What to search for, given what this founder cares about.

    Obsessions first: what someone returns to unpaid is the best available
    proxy for where they will keep looking when it stops being fun. Skills are
    the fallback because an edge is still a place to look, and a generic query
    would return generic pain.
    """
    if focus:
        return f"{focus} problems complaints unmet need"

    def values(kind: FactKind) -> list[str]:
        return [fact.value for fact in memory.profile if fact.kind is kind]

    terms = (values(FactKind.OBSESSION) or values(FactKind.SKILL))[:2]
    return " ".join([*terms, "problems complaints unmet need"])


def _prompt(
    memory: MemorySlice,
    sources: list,
    bodies: dict[uuid.UUID, str],
    focus: str | None,
) -> str:
    """Number the facts as well as the sources.

    Both are things the model must point at rather than paraphrase, so both
    are numbered the same way and for the same reason.
    """
    facts = "\n".join(
        f"[fact {index}] ({fact.kind.value}) {fact.value} "
        f"— {fact.source}, confidence {fact.confidence:.1f}"
        for index, fact in enumerate(memory.profile, start=1)
    )

    dead = ""
    if memory.dead_ideas:
        killed = "\n".join(
            f"  {idea.title} — killed: {idea.kill_reason}" for idea in memory.dead_ideas
        )
        dead = f"\n\nIDEAS THIS FOUNDER HAS ALREADY KILLED\n{killed}"

    aim = f"\n\nThe founder wants to look at: {focus}" if focus else ""

    return (
        f"WHAT IS KNOWN ABOUT THIS FOUNDER\n{facts}{dead}{aim}\n\n"
        f"Sources on problems people are having:\n\n{number_sources(sources, bodies)}"
    )

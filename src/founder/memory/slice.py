"""The task-scoped view of memory a specialist receives.

Specialists never query the database (spec section 3). The orchestrator
assembles this object and passes it down, which earns its place three ways:
specialists stay testable with a hand-written slice and no database, token
spend is bounded regardless of how long the founder's history gets, and
retrieval quality is tuned in one place rather than in seven agents.

``render`` is the other half of the boundary. A slice that specialists each
formatted their own way would drift into seven prompt dialects, and a change
to how memory is presented would mean seven edits and seven chances to forget
one.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone

from founder.memory.records import (
    ConversationTurn,
    DeadIdea,
    Direction,
    EvidenceItem,
    Idea,
    IdeaStatus,
    ProfileFact,
    Strength,
)
from founder.memory.retrieval import Conflict, conflicts, rank_facts, rank_turns
from founder.models.embeddings import Embedder


@dataclass(frozen=True)
class SliceLimits:
    """What a slice is allowed to cost.

    These are ceilings, not targets. A slice that grew with history would put
    a founder's thousandth conversation over the context limit, and the agent
    would start failing on exactly the history that makes it valuable.
    """

    profile: int = 8
    evidence: int = 12
    dead_ideas: int = 6
    recent: int = 6
    #: Long turns are trimmed rather than dropped: the first sentences of a
    #: fragment are what makes it recognisable.
    fragment_chars: int = 400


@dataclass(frozen=True)
class Scorecard:
    """A tally of evidence by direction and strength.

    Deliberately a tally and not a single number. "11 supporting anecdotes, 2
    refuting signals, zero proof" is a sentence a founder can argue with; a
    score of 0.62 is not. The weighted aggregation the Critic will need is a
    M2 question (spec section 9.3), and inventing it early would bake in a
    rubric nobody has calibrated.
    """

    counts: dict[tuple[Direction, Strength], int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def by_direction(self, direction: Direction) -> int:
        return sum(count for (way, _), count in self.counts.items() if way is direction)

    def proof_count(self) -> int:
        return sum(count for (_, strength), count in self.counts.items() if strength is Strength.PROOF)

    def describe(self) -> str:
        if not self.total:
            return "no evidence gathered yet"
        return (
            f"{self.by_direction(Direction.SUPPORTS)} supporting, "
            f"{self.by_direction(Direction.REFUTES)} refuting, "
            f"{self.by_direction(Direction.NEUTRAL)} neutral; "
            f"{self.proof_count()} of proof strength"
        )


@dataclass(frozen=True)
class MemorySlice:
    profile: list[ProfileFact] = field(default_factory=list)
    active_idea: Idea | None = None
    evidence: list[EvidenceItem] = field(default_factory=list)
    dead_ideas: list[DeadIdea] = field(default_factory=list)
    recent: list[ConversationTurn] = field(default_factory=list)
    #: Contradictions found while ranking. Surfaced, never resolved here.
    conflicts: list[Conflict] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        """True when there is nothing to tell a specialist about this founder.

        Worth checking before a run: a system with an empty profile gives
        generic advice, and saying so is more useful than pretending.
        """
        return not (self.profile or self.active_idea or self.evidence or self.dead_ideas or self.recent)

    def scorecard(self) -> Scorecard:
        counts: dict[tuple[Direction, Strength], int] = {}
        for item in self.evidence:
            key = (item.direction, item.strength)
            counts[key] = counts.get(key, 0) + 1
        return Scorecard(counts=counts)

    def render(self, *, fragment_chars: int = SliceLimits.fragment_chars) -> str:
        """The block a specialist sees above its own brief.

        Facts carry their provenance and confidence because a specialist
        should weigh "the founder said so" differently from "another agent
        guessed"; hiding that distinction is how an inference hardens into a
        fact nobody can trace.
        """
        lines: list[str] = []

        if self.profile:
            lines.append("WHAT IS KNOWN ABOUT THIS FOUNDER")
            lines += [
                f"  [{fact.kind.value}] {fact.value} "
                f"({fact.source}, confidence {fact.confidence:.1f})"
                for fact in self.profile
            ]

        if self.conflicts:
            lines += ["", "UNRESOLVED CONTRADICTIONS (ask before relying on either)"]
            lines += [f"  {conflict.describe()}" for conflict in self.conflicts]

        if self.active_idea is not None:
            lines += [
                "",
                "ACTIVE IDEA",
                f"  {self.active_idea.title} — {self.active_idea.one_liner}"
                f" [{self.active_idea.status.value}]",
            ]

        if self.evidence:
            lines += ["", f"EVIDENCE SO FAR ({self.scorecard().describe()})"]
            lines += [
                f"  {item.direction.value}/{item.strength.value}: {item.claim}"
                f" (via {item.gathered_by})"
                for item in self.evidence
            ]

        if self.dead_ideas:
            # Kill reasons travel with the titles. Without the reason this
            # section reads as a list of things to avoid, when what it is is a
            # list of things already learned.
            lines += ["", "IDEAS ALREADY KILLED (do not re-propose without new evidence)"]
            lines += [f"  {dead.title} — killed: {dead.kill_reason}" for dead in self.dead_ideas]

        if self.recent:
            lines += ["", "RELEVANT EARLIER CONVERSATION"]
            lines += [
                f"  {turn.role.value}: {_trim(turn.body, fragment_chars)}" for turn in self.recent
            ]

        return "\n".join(lines)


    def render_for_critic(self) -> str:
        """The idea and the evidence log. Nothing else. Spec section 4.6.

        The Critic's first structural defence against sycophancy is that it
        never sees the founder's enthusiasm or the other agents' optimism. So
        this deliberately drops what ``render`` includes: the profile, because
        a list of the founder's skills and obsessions is an argument for the
        idea; the conversation history, because that is where the enthusiasm
        actually lives; and the conflicts, because resolving those is the
        founder's job, not the Critic's.

        The dead ideas stay — the Critic is asked for a graveyard analysis,
        and the kill reasons are what one is made of.
        """
        lines: list[str] = []

        if self.active_idea is not None:
            lines += [
                "THE IDEA UNDER REVIEW",
                f"  {self.active_idea.title} — {self.active_idea.one_liner}",
            ]

        lines += ["", f"THE EVIDENCE LOG ({self.scorecard().describe()})"]
        if self.evidence:
            lines += [
                f"  {item.direction.value}/{item.strength.value}: {item.claim}"
                f" (via {item.gathered_by})"
                for item in self.evidence
            ]
        else:
            # An empty section would read as "no evidence needed". Saying it
            # outright is the single most useful input a Critic can have.
            lines.append("  (nothing has been gathered — no claim here has been tested)")

        if self.dead_ideas:
            lines += ["", "THIS FOUNDER'S OWN GRAVEYARD"]
            lines += [f"  {dead.title} — killed: {dead.kill_reason}" for dead in self.dead_ideas]

        return "\n".join(lines)


def _trim(text: str, limit: int) -> str:
    collapsed = " ".join(text.split())
    return collapsed if len(collapsed) <= limit else collapsed[: limit - 1].rstrip() + "…"


def assemble(
    store,
    *,
    founder_id: uuid.UUID,
    task: str,
    active_idea_id: uuid.UUID | None = None,
    now: datetime | None = None,
    limits: SliceLimits = SliceLimits(),
    embedder: Embedder | None = None,
) -> MemorySlice:
    """Build the slice for one task.

    ``task`` is what the founder actually asked, and it is what everything is
    ranked against. Passing a topic here rather than a fixed query is the
    difference between a slice about this founder's dental research and a
    slice about whatever they mentioned most recently.
    """
    at = now or datetime.now(timezone.utc)

    facts = store.profile_facts(founder_id, now=at)
    active_idea = store.idea(active_idea_id) if active_idea_id else None

    dead = [
        DeadIdea(title=idea.title, kill_reason=idea.kill_reason or "")
        for idea in store.ideas(founder_id, statuses=[IdeaStatus.KILLED])
    ][: limits.dead_ideas]

    evidence = store.evidence(active_idea.id)[: limits.evidence] if active_idea else []

    # Search first, then top up with the newest turns: recall answers "have we
    # discussed this", recency answers "what were we just doing", and a slice
    # missing either one feels amnesiac in a different way.
    recalled = store.search_turns(founder_id, task, limit=limits.recent)
    seen = {turn.id for turn in recalled}
    recent = recalled + [
        turn for turn in store.turns(founder_id, limit=limits.recent) if turn.id not in seen
    ]

    return MemorySlice(
        profile=rank_facts(facts, task, now=at, limit=limits.profile, embedder=embedder),
        active_idea=active_idea,
        evidence=evidence,
        dead_ideas=dead,
        recent=rank_turns(recent, task, now=at, limit=limits.recent, embedder=embedder),
        conflicts=_visible_conflicts(facts, limits.profile),
    )


def _visible_conflicts(facts: Sequence[ProfileFact], limit: int) -> list[Conflict]:
    """Contradictions worth showing, capped alongside the profile itself."""
    return conflicts(facts)[:limit]

"""The typed rows founder memory is made of.

Memory is written explicitly, never as a side effect, and every write carries
provenance and a timestamp (spec section 3). These types are where that rule
lives: a fact with no source cannot be constructed, a killed idea with no kill
reason cannot be constructed, and an inference cannot claim more confidence
than an inference is allowed.

The validators here mirror the CHECK constraints in the migration on purpose.
The database is the backstop for anything that reaches it by another route;
these run before a bad row is built at all. Note that none of these types are
ever shown to a model — where a model must obey a rule, the rule belongs in
the schema it is sent, not in a validator it cannot see.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Self

from pydantic import BaseModel, Field, model_validator

# The report vocabulary and the stored vocabulary are the same vocabulary.
# Two enums with the same members would drift the first time one gained a
# value, and the drift would show up as evidence that fails to round-trip.
from founder.agents.contracts import Direction, SignalKind, Strength


class RuleViolation(Exception):
    """A write that would break one of memory's own rules.

    Both stores raise this and only this, so a caller handling "the founder
    tried to kill an idea without a reason" writes one except clause rather
    than one per storage backend. Without it the in-memory store would raise a
    pydantic error and Postgres a driver error, and callers would end up
    catching ``Exception`` — which is how a genuine bug gets swallowed.
    """


class FactKind(str, Enum):
    """The things worth knowing about a founder. Spec section 3.

    ``link`` names where the founder exists in writing. Onboarding writes it
    from a regex rather than from a model, because a URL needs no judgement to
    recognise and a model that alters one character of one produces a link
    that resolves to nothing.
    """

    SKILL = "skill"
    NETWORK = "network"
    CAPITAL = "capital"
    OBSESSION = "obsession"
    CONSTRAINT = "constraint"
    LINK = "link"
    MARKET = "market"


#: What each kind means, in the words a model is given. Five bare enum values
#: are not a taxonomy — asked to classify against them, a real model filed
#: "shipped a payments integration" under `network` and `capital` on
#: successive runs. The glossary lives here, next to the enum, so every schema
#: that offers these choices offers the same definitions of them.
#:
#: Every kind the enum offers is defined here, `link` included. Onboarding
#: does not need the definition — its links come from a regex — but the enum
#: is what a model sees, and an undefined choice in a list of defined ones is
#: the bug this glossary was written to fix.
FACT_KIND_GLOSSARY = (
    "skill: something this founder can do or has personally built. "
    "network: specific people or groups they have unusual access to. "
    "capital: money, runway, budget, or funding already raised. "
    "obsession: a problem they return to when nobody is paying them to. "
    "constraint: something that rules ideas out — hours per week, location, "
    "obligations, things they will not do. "
    "link: a URL the founder gave for their own profile or writing. Only ever "
    "a URL copied from what they said, never one you construct for them. "
    "market: which market they sell into — a country, a city, a segment. What "
    "bounds the addressable market, not where they happen to live."
)

#: Facts that rot. "Has six months of runway" is true in March and dangerous in
#: September, so these kinds get an expiry even when none was stated. Note what
#: this costs when a fact is misfiled: a skill labelled `capital` silently
#: expires in 90 days and disappears from the founder's profile.
VOLATILE_KINDS = frozenset({FactKind.CAPITAL, FactKind.CONSTRAINT})

#: How long a volatile fact is trusted when the founder gave no horizon.
DEFAULT_STALE_AFTER_DAYS = 90

#: Provenance for something the founder said in their own words.
STATED_BY_FOUNDER = "stated_by_founder"

#: Anti-rot rule 2: only founder statements exceed this.
INFERENCE_CONFIDENCE_CAP = 0.7


def inferred_by(agent: str) -> str:
    """Provenance for a fact an agent concluded rather than was told."""
    return f"inferred:{agent}"


def is_inference(source: str) -> bool:
    return source.startswith("inferred:")


class ProfileFact(BaseModel):
    """One thing known about the founder, with where it came from."""

    id: uuid.UUID
    founder_id: uuid.UUID
    kind: FactKind
    value: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    #: 'stated_by_founder' | 'inferred:<agent>' | a url. Never blank.
    source: str = Field(min_length=1)
    observed_at: datetime
    stale_after: datetime | None = None

    @model_validator(mode="after")
    def _inferences_are_capped(self) -> Self:
        if is_inference(self.source) and self.confidence > INFERENCE_CONFIDENCE_CAP:
            raise ValueError(
                f"inferred facts are capped at confidence {INFERENCE_CONFIDENCE_CAP}, "
                f"got {self.confidence}"
            )
        return self

    def is_stale(self, now: datetime) -> bool:
        """True once the fact has outlived the horizon it was given."""
        return self.stale_after is not None and self.stale_after <= now


class IdeaStatus(str, Enum):
    EXPLORING = "exploring"
    VALIDATING = "validating"
    ACTIVE = "active"
    KILLED = "killed"


class Idea(BaseModel):
    id: uuid.UUID
    founder_id: uuid.UUID
    title: str = Field(min_length=1)
    one_liner: str = Field(min_length=1)
    status: IdeaStatus
    kill_reason: str | None = None
    created_at: datetime

    @model_validator(mode="after")
    def _killing_requires_a_reason(self) -> Self:
        """A killed idea must say why.

        Kill reasons are the whole point of keeping dead ideas: without one,
        the system re-proposes the same idea six weeks later.
        """
        if self.status is IdeaStatus.KILLED and not (self.kill_reason or "").strip():
            raise ValueError("an idea cannot be killed without a kill reason")
        return self


class DeadIdea(BaseModel):
    """Title and kill reason only — what a memory slice carries about the dead.

    Deliberately not the full idea: the slice needs enough to stop a proposal
    being repeated, and nothing more, so history stays cheap in tokens no
    matter how many ideas have been through it.
    """

    title: str
    kill_reason: str


class EvidenceItem(BaseModel):
    """One claim for or against an idea. direction x strength is the scorecard."""

    id: uuid.UUID
    founder_id: uuid.UUID
    idea_id: uuid.UUID
    claim: str = Field(min_length=1)
    direction: Direction
    strength: Strength
    source_id: uuid.UUID | None = None
    #: Which agent gathered it. No anonymous evidence.
    gathered_by: str = Field(min_length=1)
    gathered_at: datetime


class Decision(BaseModel):
    """A decision and its rationale, optionally with a date to revisit it."""

    id: uuid.UUID
    founder_id: uuid.UUID
    idea_id: uuid.UUID | None
    decision: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    made_at: datetime
    revisit_after: datetime | None = None


class Role(str, Enum):
    FOUNDER = "founder"
    AGENT = "agent"


class ConversationTurn(BaseModel):
    id: uuid.UUID
    founder_id: uuid.UUID
    role: Role
    #: Which specialist spoke, when the speaker was not the founder.
    agent: str | None
    body: str = Field(min_length=1)
    created_at: datetime


class SignalStatus(str, Enum):
    """Where a detected signal got to. Only ``surfaced`` reached the founder."""

    DETECTED = "detected"
    SUPPRESSED = "suppressed"
    SURFACED = "surfaced"


class Signal(BaseModel):
    """A change event Signal Scout found. Scored, stored, rarely surfaced.

    Most rows here were never shown to anybody, and that is the design rather
    than waste: a suppressed signal is how the system remembers it has already
    considered an event and decided against it. Without those rows the same
    mundane news is re-scored every week.
    """

    id: uuid.UUID
    founder_id: uuid.UUID
    kind: SignalKind
    summary: str = Field(min_length=1)
    source_id: uuid.UUID | None = None
    #: Dedup key, so the same event never surfaces twice.
    content_hash: str = Field(min_length=1)
    fit_score: float = Field(ge=0.0, le=1.0)
    status: SignalStatus
    detected_at: datetime
    surfaced_at: datetime | None = None


@dataclass(frozen=True)
class DeletedCounts:
    """What a founder's memory contained, counted as it was removed.

    Returned rather than discarded so the number shown to the founder before
    the delete and the number of rows the delete removed are one measurement
    taken once. A confirmation prompt quoting a separately-counted figure is a
    confirmation that can be wrong about what it is asking permission for.
    """

    facts: int = 0
    turns: int = 0
    ideas: int = 0
    evidence: int = 0
    decisions: int = 0
    signals: int = 0
    sources: int = 0

    def total(self) -> int:
        return (
            self.facts
            + self.turns
            + self.ideas
            + self.evidence
            + self.decisions
            + self.signals
            + self.sources
        )

    def lines(self) -> list[str]:
        """Each non-empty count, labelled, for a confirmation prompt."""
        labelled = (
            (self.facts, "profile facts"),
            (self.turns, "conversation turns"),
            (self.ideas, "ideas"),
            (self.evidence, "evidence items"),
            (self.decisions, "decisions"),
            (self.signals, "signals"),
            (self.sources, "cached sources"),
        )
        return [f"{count} {label}" for count, label in labelled if count]

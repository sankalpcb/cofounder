"""Shared report primitives every specialist returns.

These types exist to make the system's worst failure modes structurally
impossible rather than merely discouraged. An agent cannot assert a claim it
cannot cite, and cannot report a market size it cannot either derive from
sourced inputs or bound with a stated-uncertainty range.
"""

import uuid
from datetime import datetime
from enum import Enum
from typing import Self

from pydantic import BaseModel, Field, model_validator


class Direction(str, Enum):
    """Which way a claim cuts for the idea it was gathered against."""

    SUPPORTS = "supports"
    REFUTES = "refutes"
    NEUTRAL = "neutral"


class Strength(str, Enum):
    """How much weight a claim can carry.

    Written criteria for telling these apart are an M2 question (spec section
    9.3). Until then the ordering is the useful part: no pile of anecdotes
    adds up to a proof, and a scorecard that hid the difference would let a
    founder mistake enthusiasm for evidence.
    """

    ANECDOTE = "anecdote"
    SIGNAL = "signal"
    PROOF = "proof"


class Citation(BaseModel):
    """A pointer into the source cache, with the text that supports the claim.

    ``quote`` is what makes tier-3 groundedness checkable without a judge: the
    eval asserts this text actually appears in the cached page.
    """

    source_id: uuid.UUID
    quote: str = Field(min_length=1)


class Finding(BaseModel):
    """An assertion an agent is making, and what backs it.

    ``direction`` and ``strength`` are how a finding becomes evidence. They are
    optional because they are meaningless without an idea to be evidence
    *for* — a dossier on a market nobody has proposed an idea about yet has
    findings but no direction. When an idea is in play, an agent that leaves
    them unset is declining to say whether its own research is good or bad
    news, so the specialists fill them.
    """

    claim: str = Field(min_length=1)
    citations: list[Citation] = Field(min_length=1)
    direction: Direction | None = None
    strength: Strength | None = None


class DerivationInput(BaseModel):
    """One sourced number feeding a calculation."""

    name: str = Field(min_length=1)
    value: float
    citation: Citation


class Derivation(BaseModel):
    """A calculation with every input sourced, so the arithmetic is auditable."""

    inputs: list[DerivationInput] = Field(min_length=1)
    formula: str = Field(min_length=1)
    result: float


class MarketSizeShape(BaseModel):
    """The market-size rule, shared by the final type and the model-facing draft.

    Both forms must reject a bare point estimate. Stating the rule twice would
    let the draft drift into permitting what the report forbids, which is the
    one place a fabricated TAM could slip through.
    """

    low: float | None = None
    high: float | None = None
    uncertainty: str | None = None

    def _derivation(self) -> object | None:
        return getattr(self, "derivation", None)

    @model_validator(mode="after")
    def _requires_derivation_or_bounded_range(self) -> Self:
        has_range = self.low is not None and self.high is not None
        if self._derivation() is None and not has_range:
            raise ValueError(
                "market size needs a derivation or a range with stated uncertainty"
            )
        if self._derivation() is None and not self.uncertainty:
            raise ValueError("a range must state why the figure is uncertain")
        return self

    @property
    def is_estimate_only(self) -> bool:
        """True when the figure is a bounded guess rather than a sourced calculation."""
        return self._derivation() is None


class MarketSize(MarketSizeShape):
    """Either a sourced derivation, or an honest range. Never a bare number."""

    derivation: Derivation | None = None


class Source(BaseModel):
    """A fetched page. Its cached text lives in the sources table, not here."""

    id: uuid.UUID
    url: str = Field(min_length=1)
    fetched_at: datetime


class SpecialistReport(BaseModel):
    """The envelope every specialist returns. Free text is never a valid return."""

    findings: list[Finding]
    sources: list[Source]
    confidence: float = Field(ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _citations_resolve_within_the_report(self) -> Self:
        """Reject citations pointing at sources the report does not carry.

        To a reader, a dangling citation is indistinguishable from a fabricated
        one. Catching it at construction means tier-3 only has to verify quote
        text, never identity.
        """
        known = {source.id for source in self.sources}
        dangling = {
            citation.source_id
            for finding in self.findings
            for citation in finding.citations
            if citation.source_id not in known
        }
        if dangling:
            ids = ", ".join(sorted(str(i) for i in dangling))
            raise ValueError(f"citations reference ids not in the report's sources: {ids}")
        return self


class ResearchDossier(SpecialistReport):
    """Market Research's output. See spec section 4.2."""

    market_size: MarketSize
    incumbents: list[str]
    why_now: str = Field(min_length=1)
    risks: list[str]

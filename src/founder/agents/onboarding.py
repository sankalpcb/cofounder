"""The founder interview: the only agent whose output is memory itself.

Everything else in the system reads `profile_facts`. This is what fills it, so
its failure mode is the one that poisons every later run: a profile of
plausible generalities — "technical founder", "interested in AI" — that fits
anybody and therefore grounds nothing. Non-genericity is the whole product.

Three mechanisms fight it, and they are the same three the research agent uses,
pointed at a different kind of source:

1. **Every fact must quote the founder.** ``evidence_span`` is copied from the
   answer and checked against it, exactly as a research citation is checked
   against a cached page. A fact the founder did not say is discarded and
   reported as discarded.
2. **Inference is labelled and capped.** A fact the model concluded rather than
   was told is stored as ``inferred:onboarding`` at confidence 0.7 or less, so
   a guess can never outrank a statement in retrieval.
3. **Volatile facts expire.** Capital and constraints get a horizon, defaulting
   to 90 days when the founder gives none, because "I have six months of
   runway" is a different sentence in March and in September.

Every rule the model must follow is in the schema it is sent. None of them are
in a validator: a rule the model cannot see is a rule it will not follow.
"""

import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Protocol

from pydantic import BaseModel, Field

from founder.agents.groundedness import quote_is_supported
from founder.memory.records import (
    DEFAULT_STALE_AFTER_DAYS,
    FACT_KIND_GLOSSARY,
    INFERENCE_CONFIDENCE_CAP,
    STATED_BY_FOUNDER,
    VOLATILE_KINDS,
    FactKind,
    ProfileFact,
    Role,
    inferred_by,
)
from founder.models import Capability, Tier

AGENT_NAME = "onboarding"

#: One opening question per kind of fact, in the order a founder can answer
#: them. Skills first among the five because it is the easiest question to
#: answer concretely, and a founder who has answered one concrete question
#: answers the next one concretely too.
#:
#: The two link questions come before all of them, and are a pair: the first
#: collects URLs, the second invites the founder to paste what is behind them.
#: A pasted profile is the founder's own account of what they shipped and who
#: they know, which is more specific than anything they will type from memory
#: at question four.
OPENING_QUESTIONS: tuple[tuple[FactKind, str], ...] = (
    (
        FactKind.LINK,
        "Where do you already exist in writing? LinkedIn, GitHub, a personal site, "
        "anywhere you have written about what you do. Paste the URLs.",
    ),
    (
        FactKind.SKILL,
        "Paste the text of your LinkedIn About and experience sections, or whatever "
        "you have written about your work. Length is fine — paste all of it.",
    ),
    (
        FactKind.SKILL,
        "What have you actually built or shipped? Name specific things, and say what "
        "you did on each rather than what the team did.",
    ),
    (
        FactKind.NETWORK,
        "Who do you have unusual access to? Specific groups of people you could get "
        "on a call this week, not a general network.",
    ),
    (
        FactKind.OBSESSION,
        "What problem do you keep coming back to when nobody is paying you to think "
        "about it?",
    ),
    (
        FactKind.CAPITAL,
        "What runway and budget are you working with, and for how long is that true?",
    ),
    (
        FactKind.CONSTRAINT,
        "What can't you do? Time per week, location, money, obligations, anything "
        "that rules an idea out regardless of how good it is.",
    ),
)

#: A ceiling on the whole interview, opening questions included. Long
#: interviews are abandoned halfway, and half an interview is worse than a
#: short one because the founder believes they have been understood. Spec
#: section 9.1 leaves the right depth to be settled empirically, which is why
#: the result reports how many questions were actually asked.
DEFAULT_MAX_QUESTIONS = 12

SYSTEM_PROMPT = """You are interviewing a founder to build a durable profile of \
who they are, so later agents can give advice that fits this person rather than \
advice that fits anybody.

Rules:
- Record only what this answer supports. Every fact quotes the answer verbatim \
in evidence_span; a fact you cannot quote is one you must not record.
- Specific over general. "Shipped a payments integration for 200 dental clinics" \
is a fact. "Technical founder" is not — it fits everybody, so it grounds nothing.
- One fact per statement. Do not bundle a skill and a constraint into one row.
- If you concluded something rather than being told it, set inferred to true. \
An honest inference is useful; an inference dressed as a statement is not.
- Ask a follow-up only when the answer was vague or hid something concrete \
worth naming. A good interview is short. Return null when the thread is done."""


class ExtractedFact(BaseModel):
    """One fact as the model is asked to express it."""

    kind: FactKind = Field(
        description=(
            "which kind of fact this is. The five choices are not "
            f"self-explanatory, so — {FACT_KIND_GLOSSARY}"
        )
    )
    value: str = Field(
        min_length=1,
        description=(
            "the fact in the founder's own terms, specific enough that it could not "
            "be said about a different founder"
        ),
    )
    evidence_span: str = Field(
        min_length=1,
        description=(
            "text copied verbatim from the founder's answer that supports this fact. "
            "Checked against the answer; a fact whose span is not found is discarded"
        ),
    )
    inferred: bool = Field(
        description=(
            "true if you concluded this rather than being told it outright. Inferred "
            "facts are stored at lower confidence, which is what makes them safe to keep"
        )
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="how sure you are, 0 to 1. Inferred facts are capped at 0.7 regardless",
    )
    expires_in_days: int | None = Field(
        default=None,
        description=(
            "how long this stays true, in whole days (write 90, not '3 months'). "
            "Required for capital and constraint facts, which go stale; null for "
            "skills, network and obsessions, which do not"
        ),
    )


class Extraction(BaseModel):
    """What the model returns for one answer."""

    facts: list[ExtractedFact] = Field(
        description="every fact this answer supports, or an empty list if it supports none"
    )
    follow_up: str | None = Field(
        default=None,
        description="one more question worth asking about this answer, or null if done",
    )


@dataclass(frozen=True)
class OnboardingResult:
    """What the interview learned, and what it threw away learning it."""

    saved: list[ProfileFact] = field(default_factory=list)
    #: Facts whose quote was not in the answer. Reported rather than dropped:
    #: a model inventing half a profile should be visible as such.
    discarded: list[ExtractedFact] = field(default_factory=list)
    questions_asked: int = 0

    def summary(self) -> str:
        parts = [f"{len(self.saved)} facts from {self.questions_asked} questions"]
        if self.discarded:
            parts.append(f"{len(self.discarded)} discarded as unsupported by the answer")
        return "; ".join(parts)


class Abandoned(Exception):
    """Raised by ``ask`` when the founder ends the interview early.

    Not an error. A founder who stops halfway has still told the system
    things, and losing them because they pressed Ctrl-D would be the system's
    fault rather than theirs.
    """


class Model(Protocol):
    def structured(self, **kwargs): ...


Ask = Callable[[str], str]


class Onboarding:
    """Interview a founder and write what they said into memory."""

    def __init__(
        self,
        *,
        model: Model,
        store,
        max_questions: int = DEFAULT_MAX_QUESTIONS,
    ) -> None:
        self._model = model
        self._store = store
        self._max_questions = max_questions

    def run(
        self, *, founder_id: uuid.UUID, ask: Ask, now: datetime | None = None
    ) -> OnboardingResult:
        """Ask, extract, store. ``ask`` puts a question to the founder.

        The interview is recorded turn by turn as it happens. A founder who
        abandons it halfway still leaves the system better informed than it
        was, and the transcript is what a later session recalls.
        """
        at = now or datetime.now(timezone.utc)
        # Each opening question targets a kind, and the model is told which:
        # that is a strong prior the interview has and the model does not.
        # Follow-ups target nothing in particular, so they carry None.
        pending: list[tuple[FactKind | None, str]] = list(OPENING_QUESTIONS)
        saved: list[ProfileFact] = []
        discarded: list[ExtractedFact] = []
        asked = 0

        while pending and asked < self._max_questions:
            target, question = pending.pop(0)
            try:
                answer = ask(question).strip()
            except Abandoned:
                break
            asked += 1

            self._store.append_turn(
                founder_id=founder_id, role=Role.AGENT, body=question, agent=AGENT_NAME
            )
            if not answer:
                # A skipped question is not an answer to extract from, and
                # calling the model on empty text invites it to fill the
                # silence with a generality.
                continue
            self._store.append_turn(founder_id=founder_id, role=Role.FOUNDER, body=answer)

            if target is FactKind.LINK:
                saved.extend(self._store_links(founder_id, answer, at))
                continue

            extraction = self._model.structured(
                tier=Tier.STRONG,
                schema=Extraction,
                system=SYSTEM_PROMPT,
                user=_prompt(question, answer, target),
                requires={Capability.STRUCTURED_OUTPUT},
            )

            for extracted in extraction.facts:
                if not quote_is_supported(extracted.evidence_span, answer):
                    discarded.append(extracted)
                    continue
                saved.append(self._store_fact(founder_id, extracted, at))

            # Follow-ups queue behind the remaining openers, so every kind of
            # fact gets asked about before any thread is pursued in depth.
            if extraction.follow_up:
                pending.append((None, extraction.follow_up))

        return OnboardingResult(saved=saved, discarded=discarded, questions_asked=asked)

    def _store_links(
        self, founder_id: uuid.UUID, answer: str, at: datetime
    ) -> list[ProfileFact]:
        """Store every URL in the answer, without asking a model to find them.

        There is no judgement here to delegate — a URL in an answer is a URL —
        and delegating it costs more than a call. A model that alters one
        character of a URL produces a link that looks right and resolves to
        nothing, which is the class of error nobody thinks to check.
        """
        return [
            self._store.save_profile_fact(
                founder_id=founder_id,
                kind=FactKind.LINK,
                value=url,
                # The founder pasted it. Nothing about a URL is inferred, so
                # nothing about it is uncertain.
                confidence=1.0,
                source=STATED_BY_FOUNDER,
                observed_at=at,
                stale_after=None,
            )
            for url in urls_in(answer)
        ]

    def _store_fact(
        self, founder_id: uuid.UUID, extracted: ExtractedFact, at: datetime
    ) -> ProfileFact:
        return self._store.save_profile_fact(
            founder_id=founder_id,
            kind=extracted.kind,
            value=extracted.value,
            confidence=confidence_for(extracted),
            source=inferred_by(AGENT_NAME) if extracted.inferred else STATED_BY_FOUNDER,
            observed_at=at,
            stale_after=stale_after_for(extracted, at),
        )


#: A URL as a founder pastes it, which is to say surrounded by prose. The
#: trailing class excludes the characters that end an English sentence rather
#: than a URL — a link inside parentheses or before a full stop is the normal
#: case in an answer, and swallowing the punctuation gives a dead link.
_URL = re.compile(r"https?://[^\s<>\"']+[^\s<>\"'.,;:!?)\]}]")


def urls_in(answer: str) -> list[str]:
    """Every distinct URL in the answer, in the order the founder wrote them.

    Deduplicated because a founder who names the same profile twice has one
    profile, and two identical facts is the rot the store exists to prevent.
    """
    seen: dict[str, None] = {}
    for match in _URL.findall(answer):
        seen.setdefault(match, None)
    return list(seen)


def confidence_for(extracted: ExtractedFact) -> float:
    """Clamp an inference to what an inference may claim.

    Enforced here rather than by asking the model to respect the cap. The
    schema does say so, but the cap is a rule the system must hold even when
    the model ignores it, and clamping is kinder than failing the run.
    """
    if extracted.inferred:
        return min(extracted.confidence, INFERENCE_CONFIDENCE_CAP)
    return extracted.confidence


def stale_after_for(extracted: ExtractedFact, at: datetime) -> datetime | None:
    """When this fact stops being trusted.

    A volatile fact with no horizon gets the default rather than living
    forever. The model is told to supply one; when it does not, a fact about
    money or time that never expires is the more dangerous of the two failures.
    """
    days = extracted.expires_in_days
    if days is None and extracted.kind in VOLATILE_KINDS:
        days = DEFAULT_STALE_AFTER_DAYS
    return at + timedelta(days=days) if days else None


def _prompt(question: str, answer: str, target: FactKind | None = None) -> str:
    """The answer, with the question that produced it and what it was after.

    An answer without its question is ambiguous — "two evenings a week" is a
    constraint or a commitment depending on what was asked — and an answer
    without the kind it was fishing for leaves the model guessing at a
    taxonomy it has only seen the labels of.
    """
    aim = (
        f"\n\nThis question was asked to learn about the founder's {target.value}. "
        "Facts of other kinds may still appear in the answer; label those correctly "
        "rather than forcing them into this one."
        if target is not None
        else ""
    )
    return f"Question asked:\n{question}{aim}\n\nThe founder answered:\n{answer}"

"""Signal Scout — watch for windows opening, and stay quiet the rest of the time.

Brief: spec section 4.7. Every other specialist is pull-based, so the system
can only react to windows the founder already noticed. "Why now" is the core
of a good startup idea, and most windows open from a change event somebody
published.

The named failure mode is **noise**, and it is not a quality problem — it is a
survival problem. The likeliest outcome for a feature like this is that it is
muted within two weeks, after which it is worth nothing however good its
judgement gets. So the defences are about restraint:

- A **hard ceiling** on how many signals a week can carry, enforced by the
  digest type rather than by a loop somebody can forget. A silent week is a
  correct outcome, not an empty result to apologise for.
- **No fit justification, no surface.** Every signal points at the specific
  ``profile_facts`` row it intersects, resolved from an index the same way
  Ideation resolves its founder fact, so a signal about nobody in particular
  is not expressible.
- **Dead ideas bury signals.** A window into something this founder already
  killed stays buried unless the fit pass says which kill reason no longer
  holds. That match is mechanical — the same term overlap the contradiction
  detector uses — so it does not depend on the model volunteering it.
- **Dedup by content hash**, so the same event never surfaces twice.

This agent never proposes an idea. Spec section 4.7 hands that to Ideation on
purpose: one ideation engine, not two that drift apart. Scout finds the window
and names the edge it intersects; converting it into something to build is
somebody else's call.

**Stateless, like every other specialist.** The two things it needs from
memory that a slice does not carry — what has already been seen, and how much
of this week's ceiling is left — arrive as arguments. Writing the detected
signals down is the orchestrator's job (``orchestrator/scheduled.py``), which
keeps this testable with a hand-written slice and no database.
"""

import hashlib
import uuid
from collections.abc import Mapping, Sequence, Set
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from founder.agents.contracts import (
    SIGNAL_KIND_GLOSSARY,
    WEEKLY_SIGNAL_CEILING,
    Citation,
    FoundersEdge,
    SignalDigest,
    SignalKind,
    Source,
    SurfacedSignal,
)
from founder.agents.groundedness import quote_is_supported
from founder.agents.sourcing import Model, Search, Store
from founder.memory.records import DeadIdea, FactKind, ProfileFact
from founder.memory.slice import MemorySlice
from founder.memory.text import overlap, tokenise
from founder.models import Capability, Tier

AGENT_NAME = "signal_scout"

#: Below this, a window is stored and never shown. Deliberately high: the cost
#: of missing a signal is that the founder finds it a week later somewhere
#: else, and the cost of surfacing a weak one is that they stop reading.
FIT_THRESHOLD = 0.6

#: How much of a killed idea's language a signal has to share before it counts
#: as being about that idea. The same asymmetric overlap the contradiction
#: detector uses, at the same sort of bar.
BURIED_OVERLAP = 0.5

#: What the sweep searches for. One framing per signal kind, because the kinds
#: *are* the seven shapes a window comes in, and a single generic query would
#: return the same news everyone else already read.
#:
#: These are the narrowing spec section 4.7 does not ask for: it lists
#: regulatory registers, Show HN, funding news, deprecation announcements and
#: five more as separate tools. Those are the tool layer section 8 names as the
#: likeliest source of schedule slip, and each one slots in behind the same
#: ``Search`` protocol when it exists.
CHANGE_FRAMINGS = (
    "new regulation rule change compliance deadline announced",
    "API deprecation sunset platform policy change shutting down",
    "cost collapse price drop now cheaper than",
    "shut down outage breach customers leaving incumbent",
    "acquired merger consolidation customers stranded",
    "surging demand waitlist backlog shortage",
    "raised funding round investors backing",
)


class DraftEvent(BaseModel):
    """One change event, as the cheap tier is asked to report it."""

    kind: SignalKind = Field(
        description=f"which kind of change this is. {SIGNAL_KIND_GLOSSARY}"
    )
    summary: str = Field(
        min_length=1,
        description=(
            "what changed, in one sentence: who, what, and when it takes effect. "
            "A change, not a topic — 'dental filings are complicated' is not an event"
        ),
    )
    quote: str = Field(
        min_length=1,
        description=(
            "the sentence from this page that reports the change, copied character "
            "for character. A span that is not in the page verbatim is discarded"
        ),
    )


class Scan(BaseModel):
    """The cheap tier's read of one page. Spec section 5: cheap scan, strong fit."""

    events: list[DraftEvent] = Field(
        description=(
            "the change events this page reports. Most pages report none — an "
            "empty list is the usual and correct answer. Do not stretch a "
            "description of how things are into an event about how they changed"
        )
    )


class DraftFit(BaseModel):
    """The strong tier's judgement on one detected event."""

    event: int = Field(ge=1, description="the number of the event this scores")
    founder_fact: int = Field(
        ge=1,
        description=(
            "the number of the founder fact this window intersects. An event that "
            "intersects none of them does not belong in your answer at all"
        ),
    )
    why_you: str = Field(
        min_length=1,
        description=(
            "why this founder specifically is placed to act on it. If the sentence "
            "would be true of any founder, this is not a fit"
        ),
    )
    why_now: str = Field(
        min_length=1,
        description="what about the timing makes this a window rather than a fact",
    )
    fit_score: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "how strongly this intersects this founder's edge. Most events score "
            "low; that is the expected answer and it costs nothing"
        ),
    )
    revives: int | None = Field(
        default=None,
        description=(
            "the number of the killed idea this reopens, if it reopens one. Null "
            "otherwise, which is the usual answer"
        ),
    )
    kill_reason_no_longer_holds: str | None = Field(
        default=None,
        description=(
            "when reviving a killed idea, what specifically this change undoes "
            "about the reason it was killed. Required to revive one"
        ),
    )


class DraftDigest(BaseModel):
    """What the strong tier returns for the whole sweep."""

    fits: list[DraftFit] = Field(
        description=(
            "only the events worth this founder's attention. Leaving an event out "
            "is the normal way to say it does not matter to them"
        )
    )
    confidence: float = Field(ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class Detected:
    """One change event and what became of it.

    Both the surfaced and the buried are described by this, because the
    orchestrator writes a row for each either way. A signal nobody was shown is
    still something the system knows, and storing it is what makes a later
    "have we seen this before" answerable.
    """

    kind: SignalKind
    summary: str
    content_hash: str
    fit_score: float
    source_id: uuid.UUID | None = None
    #: Why it was buried, or None when it reached the founder.
    suppressed_because: str | None = None

    @property
    def surfaced(self) -> bool:
        return self.suppressed_because is None


@dataclass(frozen=True)
class ScoutResult:
    """The digest, and the far larger pile of things it decided not to say.

    ``detected`` is the deliverable on a quiet week. A digest with nothing in
    it is indistinguishable from a scout that is broken, unless it can say it
    read forty pages, found nine events, and buried all nine for reasons.
    """

    digest: SignalDigest
    detected: list[Detected] = field(default_factory=list)
    #: Pages read by the cheap scan.
    scanned: int = 0
    #: Events dropped before scoring — a quote not in its page, or an index
    #: pointing at an event or a fact that does not exist.
    dropped: list[str] = field(default_factory=list)

    @property
    def suppressed(self) -> list[Detected]:
        return [event for event in self.detected if not event.surfaced]


SCAN_PROMPT = """You are reading a web page for one thing only: did something \
change?

A change event is something that happened or is about to: a rule taking \
effect, an API being retired, a price collapsing, a company shutting down, an \
acquisition, a surge in demand, money moving. Not a description of how things \
are, however interesting.

Rules:
- Copy the reporting sentence verbatim, character for character. A quote you \
have tidied up is a quote that will be thrown away.
- Say when it takes effect if the page says.
- Most pages report no change at all. Returning nothing is the usual answer \
and it is the right one; do not stretch a background fact into an event."""


FIT_PROMPT = """You are deciding which of these change events one specific \
founder should be interrupted for, and you are strongly biased towards none of \
them.

You are given numbered facts about this founder and numbered change events. \
Two or three events a week reach a founder; a typical week's answer is an \
empty list.

Rules:
- Score an event only if it intersects a numbered founder fact. Name the fact \
by number. If the reason you give would be just as true for any other founder, \
it is not a fit and the event does not belong in your answer.
- Do not propose ideas. Your job is the window and who it belongs to; turning \
that into something to build is another agent's job.
- If an event reopens an idea this founder already killed, say which one and \
say exactly what about the change undoes the reason they killed it. Without \
that, a dead idea stays dead.
- Leaving an event out is not a failure to answer. It is the answer."""


class SignalScout:
    """Find the windows; surface almost none of them. Spec section 4.7."""

    def __init__(self, *, search: Search, model: Model, store: Store) -> None:
        self._search = search
        self._model = model
        self._store = store

    def scan(
        self,
        *,
        founder_id: uuid.UUID,
        memory: MemorySlice,
        seen: Set[str] = frozenset(),
        remaining: int = WEEKLY_SIGNAL_CEILING,
        per_query: int = 4,
    ) -> ScoutResult:
        """Sweep for change events and decide which, if any, are worth saying.

        ``seen`` holds content hashes from earlier runs and ``remaining`` how
        much of this week's ceiling is left. Both are memory the orchestrator
        holds; passing them in is what keeps this agent stateless and testable
        without a database.
        """
        sources, bodies = self._sweep(founder_id, memory, per_query)
        detected, dropped = self._detect(sources, bodies)

        # Dedup before scoring, not after. Deduping afterwards pays the strong
        # tier to re-decide something already decided, and then reports the
        # result as a fit judgement — last week's news comes back as "not tied
        # to anything about this founder", which is a different claim and an
        # untrue one.
        events = [event for event in detected if event.content_hash not in seen]
        repeats = [_buried(event, "already reported") for event in detected if event not in events]

        if not events:
            return ScoutResult(
                digest=_empty(sources),
                detected=repeats,
                scanned=len(sources),
                dropped=dropped,
            )

        draft = self._model.structured(
            tier=Tier.STRONG,
            schema=DraftDigest,
            system=FIT_PROMPT,
            user=_fit_prompt(memory, events),
            requires={Capability.STRUCTURED_OUTPUT, Capability.LONG_CONTEXT},
        )
        return _assemble(
            draft=draft,
            events=events,
            repeats=repeats,
            sources=sources,
            memory=memory,
            remaining=remaining,
            scanned=len(sources),
            dropped=dropped,
        )

    def _sweep(
        self, founder_id: uuid.UUID, memory: MemorySlice, per_query: int
    ) -> tuple[list[Source], dict[uuid.UUID, str]]:
        """Search every framing, caching each page once however often it comes back.

        Deduplicated by url before anything is read, because the framings
        overlap by design and paying the cheap tier twice for one page is the
        saving this split exists to make.

        A sweep that finds nothing does not raise, unlike every other
        specialist's ``gather``. Those are answering a question the founder
        asked, where silence is a failure; this one was started by a clock, and
        silence is the expected result.
        """
        sources: list[Source] = []
        bodies: dict[uuid.UUID, str] = {}
        by_url: dict[str, Source] = {}

        for query in sweep_queries(memory):
            for result in self._search.search(query, max_results=per_query):
                if result.url in by_url:
                    continue
                source = self._store.save_source(
                    founder_id=founder_id,
                    url=result.url,
                    title=result.title,
                    body=result.body,
                )
                by_url[result.url] = source
                sources.append(source)
                bodies[source.id] = result.body

        return sources, bodies

    def _detect(
        self, sources: Sequence[Source], bodies: Mapping[uuid.UUID, str]
    ) -> tuple[list["_Event"], list[str]]:
        """Read every page on the cheap tier. Spec section 5.

        The quote check is the same one mining uses, and for the same reason: a
        scanner that paraphrased would produce events that read like the page
        and cannot be cited back to it, and the founder would be shown a
        quotation the source does not contain.
        """
        events: list[_Event] = []
        dropped: list[str] = []

        for source in sources:
            body = bodies.get(source.id, "")
            scan = self._model.structured(
                tier=Tier.CHEAP,
                schema=Scan,
                system=SCAN_PROMPT,
                user=f"Page ({source.url}):\n\n{body}",
                requires={Capability.STRUCTURED_OUTPUT},
            )
            for drafted in scan.events:
                if not quote_is_supported(drafted.quote, body):
                    dropped.append(drafted.summary)
                    continue
                events.append(_Event(drafted=drafted, source=source))

        return events, dropped


@dataclass(frozen=True)
class _Event:
    """A detected event and the page it was read from."""

    drafted: DraftEvent
    source: Source

    @property
    def content_hash(self) -> str:
        return content_hash(self.source.url, self.drafted.quote)


def content_hash(url: str, quote: str) -> str:
    """The dedup key, so the same event never surfaces twice.

    The page plus what it said, with the quote reduced to its content words so
    a scan that grabbed one clause more than last time still collides. What
    this deliberately does not do is match the same event reported by two
    different outlets — that needs semantic comparison, and the embedder this
    system does not yet have (spec section 3). Two outlets, two signals, is the
    known cost.
    """
    normalised = " ".join(tokenise(quote))
    return hashlib.sha256(f"{url}\n{normalised}".encode()).hexdigest()


def sweep_queries(memory: MemorySlice) -> list[str]:
    """One query per signal kind, aimed at what this founder could act on.

    The framings alone would return the world's news. Pairing each with the
    founder's own terms is what makes a sweep for *this* founder cheaper than a
    sweep for everyone, and it is the same ordering Ideation uses: obsessions
    first, because what somebody returns to unpaid is the best available proxy
    for where they will still be looking in a year.
    """

    def values(kind: FactKind) -> list[str]:
        return [fact.value for fact in memory.profile if fact.kind is kind]

    terms = (values(FactKind.OBSESSION) or values(FactKind.SKILL))[:2]
    focus = " ".join(terms)
    return [f"{focus} {framing}".strip() for framing in CHANGE_FRAMINGS]


def _empty(sources: Sequence[Source]) -> SignalDigest:
    """A digest with nothing in it. The most common correct answer."""
    return SignalDigest(findings=[], sources=list(sources), confidence=0.0, signals=[])


def _assemble(
    *,
    draft: DraftDigest,
    events: Sequence[_Event],
    repeats: Sequence[Detected],
    sources: Sequence[Source],
    memory: MemorySlice,
    remaining: int,
    scanned: int,
    dropped: list[str],
) -> ScoutResult:
    """Turn scored events into a digest, burying everything that has to be buried.

    Every rule applied here is mechanical. The model has already said what it
    thinks; what happens next — the threshold, the graveyard, the ceiling —
    does not consult it again, because a model that could argue its way past
    the ceiling would eventually be asked to.
    """
    surfaced: list[SurfacedSignal] = []
    detected: list[Detected] = list(repeats)
    dropped = list(dropped)

    scored = _score(draft, events, memory.profile, dropped)

    # Highest fit first, so the ceiling cuts the weakest rather than whatever
    # the model happened to list last.
    for event, fit, edge in sorted(scored, key=lambda item: item[1].fit_score, reverse=True):
        reason = _suppression(fit, event, memory.dead_ideas)

        if reason is None and len(surfaced) >= max(remaining, 0):
            reason = (
                f"over this week's ceiling of {WEEKLY_SIGNAL_CEILING}"
                if remaining >= WEEKLY_SIGNAL_CEILING
                else f"this week's ceiling had {max(remaining, 0)} left"
            )

        if reason is None:
            surfaced.append(
                SurfacedSignal(
                    kind=event.drafted.kind,
                    summary=event.drafted.summary,
                    why_now=fit.why_now,
                    why_you=edge,
                    citation=Citation(source_id=event.source.id, quote=event.drafted.quote),
                    fit_score=fit.fit_score,
                )
            )

        detected.append(_buried(event, reason, fit_score=fit.fit_score))

    detected += _unscored(events, scored)

    return ScoutResult(
        digest=SignalDigest(
            findings=[],
            sources=list(sources),
            confidence=draft.confidence,
            open_questions=draft.open_questions,
            signals=surfaced,
        ),
        detected=detected,
        scanned=scanned,
        dropped=dropped,
    )


def _score(
    draft: DraftDigest,
    events: Sequence[_Event],
    facts: Sequence[ProfileFact],
    dropped: list[str],
) -> list[tuple[_Event, DraftFit, FoundersEdge]]:
    """Pair each scored event with the founder fact it claims to intersect.

    An index pointing past either list drops that fit rather than raising. The
    lesson is the one the live tier-5 run taught the Critic: citation by index
    makes a fabricated id inexpressible and leaves an out-of-range integer
    perfectly expressible, and losing a whole week's digest to one bad number
    is the wrong price.
    """
    scored: list[tuple[_Event, DraftFit, FoundersEdge]] = []

    for fit in draft.fits:
        if fit.event > len(events):
            dropped.append(f"a fit citing event {fit.event}, of {len(events)} found")
            continue
        event = events[fit.event - 1]

        if fit.founder_fact > len(facts):
            dropped.append(
                f"{event.drafted.summary} — cited fact {fit.founder_fact}, "
                f"of {len(facts)} known"
            )
            continue
        fact = facts[fit.founder_fact - 1]

        scored.append(
            (event, fit, FoundersEdge(fact_id=fact.id, fact_value=fact.value, why=fit.why_you))
        )

    return scored


def _buried(event: "_Event", reason: str | None, *, fit_score: float = 0.0) -> Detected:
    """Record what became of one event, in the form the orchestrator stores."""
    return Detected(
        kind=event.drafted.kind,
        summary=event.drafted.summary,
        content_hash=event.content_hash,
        fit_score=fit_score,
        source_id=event.source.id,
        suppressed_because=reason,
    )


def _suppression(
    fit: DraftFit,
    event: _Event,
    dead_ideas: Sequence[DeadIdea],
) -> str | None:
    """Why this window stays buried, or None if it does not.

    Dedup is deliberately not here: an event already seen is filtered out
    before the fit pass runs, so by this point every event is one nobody has
    been shown.
    """
    if fit.fit_score < FIT_THRESHOLD:
        return f"fit {fit.fit_score:.2f} is below the {FIT_THRESHOLD:.2f} bar"

    buried = _buries(event.drafted.summary, dead_ideas)
    if buried is not None and not _revives(fit, buried, dead_ideas):
        return f"about {buried.title!r}, which was killed: {buried.kill_reason}"

    return None


def _buries(summary: str, dead_ideas: Sequence[DeadIdea]) -> DeadIdea | None:
    """The killed idea this event is about, if it is about one.

    Mechanical, on purpose. Asking the model whether a signal touches a dead
    idea makes the graveyard a suggestion, and the whole value of a kill reason
    is that it holds when nobody is looking.
    """
    for dead in dead_ideas:
        if overlap(f"{dead.title} {dead.kill_reason}", summary) >= BURIED_OVERLAP:
            return dead
    return None


def _revives(fit: DraftFit, buried: DeadIdea, dead_ideas: Sequence[DeadIdea]) -> bool:
    """True when the fit names this idea and says what its kill reason no longer covers."""
    if fit.revives is None or not (fit.kill_reason_no_longer_holds or "").strip():
        return False
    if fit.revives > len(dead_ideas):
        return False
    return dead_ideas[fit.revives - 1] is buried


def _unscored(
    events: Sequence[_Event], scored: Sequence[tuple[_Event, DraftFit, FoundersEdge]]
) -> list[Detected]:
    """Events the fit pass left out, recorded as the refusals they are.

    Omission is how the fit prompt asks the model to say "not for this
    founder", so these are judgements rather than losses — but they are still
    events the system found, and a week that buried nine of them should be able
    to say so.
    """
    kept = {id(event) for event, _, _ in scored}
    return [
        _buried(event, "the fit pass did not tie it to anything about this founder")
        for event in events
        if id(event) not in kept
    ]


def _fit_prompt(memory: MemorySlice, events: Sequence[_Event]) -> str:
    """Number the facts, the graveyard and the events, so all three are pointed at."""
    facts = "\n".join(
        f"[fact {index}] ({fact.kind.value}) {fact.value}"
        for index, fact in enumerate(memory.profile, start=1)
    )

    dead = ""
    if memory.dead_ideas:
        killed = "\n".join(
            f"[killed {index}] {idea.title} — killed: {idea.kill_reason}"
            for index, idea in enumerate(memory.dead_ideas, start=1)
        )
        dead = f"\n\nIDEAS THIS FOUNDER HAS ALREADY KILLED\n{killed}"

    found = "\n\n".join(
        f"[event {index}] ({event.drafted.kind.value}) {event.drafted.summary}\n"
        f"  from {event.source.url}\n"
        f'  "{event.drafted.quote}"'
        for index, event in enumerate(events, start=1)
    )

    return (
        f"WHAT IS KNOWN ABOUT THIS FOUNDER\n{facts}{dead}\n\n"
        f"CHANGE EVENTS FOUND THIS WEEK\n\n{found}"
    )

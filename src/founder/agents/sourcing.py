"""The citation machinery every sourced specialist shares.

Market Research established the shape (see ``research.py``): the model cites
sources by **index** into a numbered list, never by id, so a fabricated
citation is not something it can express — it has no way to spell an id that
did not come from a page this run fetched. Every quote is then checked against
the cached text before the claim is allowed out.

Five more specialists need exactly that, and five copies of it would drift.
The first copy to relax its quote check would produce a report that looks
identical to a grounded one, which is the failure the whole design exists to
prevent. So it lives here once, and each specialist supplies only what is
specific to it: its own draft schema, its own prompt, its own report type.

What deliberately does *not* live here: what a specialist searches for, and
what it does with what survives. Those are the parts that differ.

The mining pass at the bottom of this module is the same story told about
tokens instead of trust. Spec section 5 puts bulk reading on the cheap tier and
judgement on the strong one, and reading is the part that scales with the
number of pages.
"""

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel, Field

from founder.agents.contracts import Citation, Direction, Finding, Source, Strength
from founder.agents.evidence import STRENGTH_RUBRIC
from founder.agents.groundedness import quote_is_supported
from founder.memory.slice import MemorySlice
from founder.models import Capability, Tier
from founder.tools.search import SearchResult


class SourcingError(Exception):
    """Raised when a run cannot produce an honestly sourced report."""


class Search(Protocol):
    def search(
        self, query: str, *, max_results: int = 5, **params
    ) -> list[SearchResult]: ...


class Store(Protocol):
    def save_source(
        self, *, founder_id: uuid.UUID, url: str, title: str, body: str
    ) -> Source: ...


class Model(Protocol):
    def structured(self, **kwargs): ...


# --------------------------------------------------------------------------
# Model-facing draft types.
#
# These mirror the report contracts with one substitution: citations are
# integer indices into the numbered sources in the prompt. That substitution
# is what makes a fabricated source id impossible rather than merely
# detectable.
# --------------------------------------------------------------------------


class DraftCitation(BaseModel):
    source: int = Field(ge=1, description="1-based index of the numbered source")
    quote: str = Field(min_length=1, description="text copied verbatim from that source")


class DraftFinding(BaseModel):
    claim: str = Field(min_length=1)
    citations: list[DraftCitation] = Field(min_length=1)
    direction: Direction = Field(
        description=(
            "whether this claim is good news for the idea in question, bad news, or "
            "neither. Neutral is a real answer; most market facts are neutral"
        )
    )
    strength: Strength = Field(
        description=f"how much weight this claim can carry. {STRENGTH_RUBRIC}"
    )


#: Sources quote money as "1.82B" or "$4.5 million". A model copying that
#: shorthand into a float silently changes the figure by orders of magnitude,
#: so every numeric field says which form it wants.
ABSOLUTE_UNITS = (
    "absolute units, never abbreviated: write 1820000000 for 1.82 billion, not 1.82"
)


@dataclass(frozen=True)
class Query:
    """One question, and how the tool layer should be asked it.

    A dataclass rather than a bare string because the parameters belong to the
    question: a funding query wants recent news and a market-size query wants
    depth, and a call carrying one set for all of them would be asking the
    wrong question two times out of three.
    """

    text: str
    time_range: str | None = None
    topic: str | None = None
    search_depth: str | None = None
    include_domains: list[str] | None = None

    def params(self) -> dict:
        """Only what was set. See the payload comment in ``tools/search.py``."""
        return {
            name: value
            for name, value in (
                ("time_range", self.time_range),
                ("topic", self.topic),
                ("search_depth", self.search_depth),
                ("include_domains", self.include_domains),
            )
            if value is not None
        }


def gather_many(
    *,
    search: Search,
    store: Store,
    queries: Sequence[Query],
    founder_id: uuid.UUID,
    max_results: int,
) -> tuple[list[Source], dict[uuid.UUID, str]]:
    """Ask several questions, and return one numbered list of what came back.

    ``max_results`` is per query rather than per call: a run asking three
    questions should not have to divide a budget between them, and a market
    size starved of sources to satisfy a funding query is a worse answer for
    no saving anybody asked for.

    Deduped by content hash rather than by URL. The same report is routinely
    served from two addresses, and two entries for one page would let a model
    cite it twice — which reads, in a numbered list, as two sources agreeing.
    """
    sources: list[Source] = []
    bodies: dict[uuid.UUID, str] = {}
    seen: set[str] = set()

    for query in queries:
        for result in search.search(query.text, max_results=max_results, **query.params()):
            digest = result.content_hash
            if digest in seen:
                continue
            seen.add(digest)
            source = store.save_source(
                founder_id=founder_id, url=result.url, title=result.title, body=result.body
            )
            sources.append(source)
            bodies[source.id] = result.body

    if not sources:
        asked = ", ".join(repr(query.text) for query in queries)
        raise SourcingError(f"search returned no sources for {asked}")

    return sources, bodies


def gather(
    *,
    search: Search,
    store: Store,
    query: str,
    founder_id: uuid.UUID,
    max_results: int,
) -> tuple[list[Source], dict[uuid.UUID, str]]:
    """Search one query, then cache every result so its text can back a citation.

    Caching at gather time is what makes tier-3 a string comparison rather
    than a re-fetch: the page a claim rests on is still there months later,
    exactly as it read when the claim was made.

    A one-query call into ``gather_many`` rather than a parallel
    implementation — the caching and the dedup are worth having exactly once.
    """
    return gather_many(
        search=search,
        store=store,
        queries=[Query(query)],
        founder_id=founder_id,
        max_results=max_results,
    )


def resolve(citation: DraftCitation, sources: Sequence[Source]) -> Citation:
    """Turn a 1-based source index into the id of a page this run fetched."""
    if citation.source > len(sources):
        raise SourcingError(
            f"citation points at source {citation.source} but only {len(sources)} were provided"
        )
    return Citation(source_id=sources[citation.source - 1].id, quote=citation.quote)


@dataclass(frozen=True)
class Verification:
    """The three things a batch of drafted findings can turn out to be.

    Two outcomes were assumed at first, and a live tier-5 run found the third.
    A claim can be supported by the page it cites, unsupported by it, or cite
    a source number that does not correspond to any page this run fetched.

    The third is not representable as a ``Finding`` — a finding must cite
    something — which is why it is a separate list of claims rather than a
    third pile of the same type.
    """

    kept: list[Finding] = field(default_factory=list)
    discarded: list[Finding] = field(default_factory=list)
    #: Claims whose every citation pointed at a source number nobody fetched.
    fabricated: list[str] = field(default_factory=list)


def verify(
    drafts: Sequence[DraftFinding],
    sources: Sequence[Source],
    bodies: Mapping[uuid.UUID, str],
) -> Verification:
    """Sort findings by what actually backs them.

    Discards are returned rather than logged away: how much a run had to throw
    out is the most direct read on whether its sources were any good, and a
    run that invented half its claims should be visible as such.

    A citation pointing past the end of the source list is forgiven *here* and
    nowhere else. Citation by index makes a fabricated source id inexpressible,
    but it leaves an out-of-range integer perfectly expressible, and the live
    suite duly found a model writing one — against the Critic, which runs with
    no sources at all when the web has nothing to say. Raising cost the entire
    critique, verdict included, over a single bad number. One finding is the
    right price for that mistake. The direct callers of ``resolve`` still
    raise, because a market size resting on a page that does not exist has no
    honest report to degrade to.
    """
    kept: list[Finding] = []
    discarded: list[Finding] = []
    fabricated: list[str] = []

    for draft in drafts:
        resolvable = [c for c in draft.citations if c.source <= len(sources)]
        if not resolvable:
            fabricated.append(draft.claim)
            continue

        citations = [resolve(citation, sources) for citation in resolvable]
        supported = [c for c in citations if quote_is_supported(c.quote, bodies.get(c.source_id, ""))]
        finding = Finding(
            claim=draft.claim,
            # A discarded finding keeps the citations it claimed, so the
            # founder can see what it tried to rest on.
            citations=supported or citations,
            direction=draft.direction,
            strength=draft.strength,
        )
        (kept if supported else discarded).append(finding)

    return Verification(kept=kept, discarded=discarded, fabricated=fabricated)


def number_sources(sources: Sequence[Source], bodies: Mapping[uuid.UUID, str]) -> str:
    """Number the sources so the model can cite them without inventing ids."""
    return "\n\n".join(
        f"[{index}] {source.url}\n{bodies.get(source.id, '')}"
        for index, source in enumerate(sources, start=1)
    )


# --------------------------------------------------------------------------
# Mining: the cheap half of the cheap/strong split.
#
# Reading forty pages is bulk work and interpreting them is not (spec section
# 5), so a cheap model reads each page for the spans that bear on the question
# and the strong model then works from those spans alone.
#
# The saving is real only if the spans are real. A miner that paraphrases
# would hand the strong model text that reads like the source but is not in
# it, every quote drawn from it would fail verification downstream, and the
# run would come back empty for a reason nobody could see. So every passage is
# checked against the cached page with the same comparison tier 3 uses, and a
# source whose passages do not survive that check keeps its full text.
# --------------------------------------------------------------------------


class Extract(BaseModel):
    """One cheap-tier read of one page."""

    passages: list[str] = Field(
        description=(
            "the spans of this page that bear on the question, each copied "
            "character for character from the page. Do not summarise, rephrase, "
            "correct or join them up — a span that is not in the page verbatim is "
            "discarded. Return an empty list if the page has nothing to do with "
            "the question; that is a useful answer, not a failure"
        )
    )


MINING_PROMPT = """You are pulling the relevant parts out of a web page for an \
analyst who will not see the rest of it.

Rules:
- Copy spans verbatim. Every character, including numbers, units and currency. \
A span you have tidied up is a span that will be thrown away.
- Keep whole sentences, and keep the sentence around a figure — a number with \
no sentence around it cannot be cited.
- Keep anything that bears on the question, including anything that cuts \
against it. You are not deciding what the answer is.
- Drop navigation, cookie notices, subscription prompts and boilerplate.
- If the page does not speak to the question at all, return no passages."""

#: What separates the kept spans in the text the strong model is shown. The
#: gap is deliberate: consecutive passages are usually not consecutive in the
#: page, and running them together would invite a quote that spans the join
#: and exists in no source.
_PASSAGE_SEPARATOR = "\n\n[...]\n\n"


@dataclass(frozen=True)
class Mining:
    """What the strong model will be shown, and what it cost to get there."""

    #: Source id to the text the synthesis prompt should use for it.
    reading: dict[uuid.UUID, str] = field(default_factory=dict)
    #: Sources whose passages did not survive the verbatim check, and so kept
    #: their full text. A long list here means the cheap tier is too cheap.
    fell_back: list[uuid.UUID] = field(default_factory=list)
    #: Sources the miner found nothing relevant in. This is where the saving
    #: comes from, so it is reported rather than inferred from a size drop.
    skipped: list[uuid.UUID] = field(default_factory=list)
    #: Characters of page text read, and characters carried forward.
    read: int = 0
    kept: int = 0

    @property
    def share_kept(self) -> float:
        """Fraction of the page text that reached the strong model."""
        return self.kept / self.read if self.read else 0.0


def mine(
    *,
    model: Model,
    query: str,
    sources: Sequence[Source],
    bodies: Mapping[uuid.UUID, str],
) -> Mining:
    """Read every source on the cheap tier, keeping only what it can quote."""
    reading: dict[uuid.UUID, str] = {}
    fell_back: list[uuid.UUID] = []
    skipped: list[uuid.UUID] = []
    read = kept = 0

    for source in sources:
        body = bodies.get(source.id, "")
        read += len(body)

        extract = model.structured(
            tier=Tier.CHEAP,
            schema=Extract,
            system=MINING_PROMPT,
            user=f"Question: {query}\n\nPage ({source.url}):\n\n{body}",
            requires={Capability.STRUCTURED_OUTPUT},
        )

        supported = [p for p in extract.passages if quote_is_supported(p, body)]

        if not extract.passages:
            skipped.append(source.id)
            continue

        if not supported:
            # Every span was invented or reworded. The page itself is still
            # good, so it travels in full rather than being lost to a bad read.
            reading[source.id] = body
            fell_back.append(source.id)
            kept += len(body)
            continue

        reading[source.id] = _PASSAGE_SEPARATOR.join(supported)
        # The passages, not the joined text: the separators are this system's
        # own punctuation, and counting them would flatter the saving by a
        # little every run and by more the more passages survived.
        kept += sum(len(passage) for passage in supported)

    return Mining(reading=reading, fell_back=fell_back, skipped=skipped, read=read, kept=kept)


def context_block(memory: MemorySlice | None) -> str:
    """What is known about this founder, above the specialist's own brief.

    Empty for an empty slice rather than a header with nothing under it: an
    empty section reads to a model as an assertion that nothing is known,
    which is a different claim from having nothing to say.
    """
    if memory is None or memory.is_empty:
        return ""
    return f"{memory.render()}\n\n"

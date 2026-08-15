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
"""

import uuid
from collections.abc import Mapping, Sequence
from typing import Protocol

from pydantic import BaseModel, Field

from founder.agents.contracts import Citation, Direction, Finding, Source, Strength
from founder.agents.evidence import STRENGTH_RUBRIC
from founder.agents.groundedness import quote_is_supported
from founder.memory.slice import MemorySlice
from founder.tools.search import SearchResult


class SourcingError(Exception):
    """Raised when a run cannot produce an honestly sourced report."""


class Search(Protocol):
    def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]: ...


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


def gather(
    *,
    search: Search,
    store: Store,
    query: str,
    founder_id: uuid.UUID,
    max_results: int,
) -> tuple[list[Source], dict[uuid.UUID, str]]:
    """Search, then cache every result so its text can back a citation later.

    Caching at gather time is what makes tier-3 a string comparison rather
    than a re-fetch: the page a claim rests on is still there months later,
    exactly as it read when the claim was made.
    """
    results = search.search(query, max_results=max_results)
    if not results:
        raise SourcingError(f"search returned no sources for {query!r}")

    sources: list[Source] = []
    bodies: dict[uuid.UUID, str] = {}
    for result in results:
        source = store.save_source(
            founder_id=founder_id, url=result.url, title=result.title, body=result.body
        )
        sources.append(source)
        bodies[source.id] = result.body
    return sources, bodies


def resolve(citation: DraftCitation, sources: Sequence[Source]) -> Citation:
    """Turn a 1-based source index into the id of a page this run fetched."""
    if citation.source > len(sources):
        raise SourcingError(
            f"citation points at source {citation.source} but only {len(sources)} were provided"
        )
    return Citation(source_id=sources[citation.source - 1].id, quote=citation.quote)


def verify(
    drafts: Sequence[DraftFinding],
    sources: Sequence[Source],
    bodies: Mapping[uuid.UUID, str],
) -> tuple[list[Finding], list[Finding]]:
    """Split findings into those their sources support and those they do not.

    Discards are returned rather than logged away: how much a run had to throw
    out is the most direct read on whether its sources were any good, and a
    run that invented half its claims should be visible as such.
    """
    kept: list[Finding] = []
    discarded: list[Finding] = []

    for draft in drafts:
        citations = [resolve(citation, sources) for citation in draft.citations]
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

    return kept, discarded


def number_sources(sources: Sequence[Source], bodies: Mapping[uuid.UUID, str]) -> str:
    """Number the sources so the model can cite them without inventing ids."""
    return "\n\n".join(
        f"[{index}] {source.url}\n{bodies.get(source.id, '')}"
        for index, source in enumerate(sources, start=1)
    )


def context_block(memory: MemorySlice | None) -> str:
    """What is known about this founder, above the specialist's own brief.

    Empty for an empty slice rather than a header with nothing under it: an
    empty section reads to a model as an assertion that nothing is known,
    which is a different claim from having nothing to say.
    """
    if memory is None or memory.is_empty:
        return ""
    return f"{memory.render()}\n\n"

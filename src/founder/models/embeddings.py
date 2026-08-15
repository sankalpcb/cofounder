"""The embedder seam.

Retrieval is specified as hybrid: lexical plus semantic. Today only the
lexical half can run, because the provider serving the muse-spark models has
no embedding model — ``GET /v1/models`` returns three chat models and nothing
else. This module is the shape the semantic half plugs into when one exists.

It is deliberately an empty seam rather than a second vendor pulled in to fill
the gap. Embeddings are semi-permanent: the column dimension follows the
model, and changing it later means a re-embed migration over every stored
fact and conversation. That is not a choice to make in passing while building
retrieval.

Until then ``profile_facts.embedding`` and ``conversations.embedding`` stay
null. A null embedding is honest. An embedding produced by a model nobody
chose would be worse than none, because retrieval would look like it was
working.
"""

from collections.abc import Sequence
from typing import Protocol

#: The dimension the schema is built for. An embedder that does not produce
#: this many components needs a migration, not a cast.
EMBEDDING_DIMENSIONS = 1536


class Embedder(Protocol):
    """What retrieval needs of any embedding model, whoever serves it."""

    @property
    def dimensions(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one vector per input, in the same order."""
        ...


def resolve_embedder() -> Embedder | None:
    """The embedder in use, or None while no provider serves one.

    Callers treat None as "run lexical only" rather than as an error: a
    system that refuses to retrieve at all because a semantic leg is missing
    would be less useful than one that retrieves by words.
    """
    return None


def cosine(left: Sequence[float], right: Sequence[float]) -> float:
    """Cosine similarity, clamped to 0..1 so it composes with the other legs.

    Negative similarity and no similarity mean the same thing for ranking —
    this text is not about that — so the clamp loses nothing worth keeping.
    """
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = sum(a * a for a in left) ** 0.5
    right_norm = sum(b * b for b in right) ** 0.5
    if not left_norm or not right_norm:
        return 0.0
    return max(0.0, dot / (left_norm * right_norm))

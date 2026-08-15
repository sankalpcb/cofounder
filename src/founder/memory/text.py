"""Tokenising, shared by both stores and by retrieval.

One tokeniser, used everywhere, is what keeps the in-memory store's lexical
search comparable to Postgres full-text search. They are not identical —
Postgres stems, this does not — but they agree on what a word is and on which
words carry no signal, which is enough for the fake to be a fair rehearsal of
the real thing.
"""

import re

_WORD = re.compile(r"[a-z0-9]+")

#: Postgres' english configuration drops these before indexing. Dropping them
#: here too keeps a query like "what is the market" from matching every row in
#: one store and nothing in the other.
_STOPWORDS = frozenset(
    """
    a about an and are as at be been but by for from had has have he her his i
    if in is it its me my of on or our so that the their them then there these
    they this to was we were what when which who will with you your
    """.split()
)


def tokenise(text: str) -> list[str]:
    """Lowercase content words, in order, duplicates kept."""
    return [word for word in _WORD.findall(text.lower()) if word not in _STOPWORDS]


def overlap(query: str, text: str) -> float:
    """Fraction of the query's distinct terms that appear in ``text``.

    Asymmetric on purpose: a long document should not be penalised for saying
    more than the query asked about, which is what a symmetric measure like
    Jaccard would do to every well-sourced page.
    """
    wanted = set(tokenise(query))
    if not wanted:
        return 0.0
    return len(wanted & set(tokenise(text))) / len(wanted)

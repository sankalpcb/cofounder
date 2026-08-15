"""Test doubles shared by more than one specialist's tests.

Each specialist's own fakes stay in its own test module, where they read
alongside the thing they stand in for. What lives here is the one double whose
*correctness* is subtle: a miner that keeps the whole page.

Mining sits between the search results and the synthesis prompt, so a test
that says nothing about the split still has to answer the cheap call. Answering
it with the whole page is what makes such a test read exactly as it did before
the split existed. Getting that wrong quietly — returning a paraphrase, say —
would push every one of those tests down the fallback path instead, and they
would still pass.
"""

from founder.agents.sourcing import Extract


def whole_page(mining_prompt: str) -> Extract:
    """Keep everything, the way a perfect miner of a wholly relevant page would.

    The prompt is question, page header, then the page, so the page is what
    follows the second blank line. Coupled to that format on purpose: if the
    format changes, this breaks loudly rather than silently keeping the header.
    """
    return Extract(passages=[mining_prompt.split("\n\n", 2)[2]])

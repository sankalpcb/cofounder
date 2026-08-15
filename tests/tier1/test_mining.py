"""The cheap/strong split: who reads the pages, and who interprets them.

Spec section 5 puts bulk reading on the cheap tier and judgement on the strong
one. The tests here pin the two properties that make that safe rather than
merely cheaper: the miner cannot paraphrase its way into a citation, and a
source it silently mangles falls back to its full text rather than vanishing.
"""

import uuid

import pytest

from founder.agents.contracts import Source
from founder.agents.sourcing import Extract, mine
from founder.models import Capability, Tier

pytestmark = pytest.mark.tier1

RELEVANT = "There are about 200,000 dental clinics operating in the United States."
BOILERPLATE = "We use cookies to improve your experience. Accept all cookies?"
BODY = f"{BOILERPLATE} {RELEVANT} Subscribe to our newsletter for more."


class FakeMiner:
    """Returns one scripted extract per source, in order."""

    def __init__(self, *extracts: Extract):
        self._extracts = list(extracts)
        self.calls: list[dict] = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        return self._extracts[len(self.calls) - 1]


def a_source(url: str = "https://example.com/a") -> Source:
    from datetime import datetime, timezone

    return Source(id=uuid.uuid4(), url=url, fetched_at=datetime.now(timezone.utc))


def test_every_source_is_read_by_the_cheap_tier():
    sources = [a_source("https://example.com/a"), a_source("https://example.com/b")]
    bodies = {source.id: BODY for source in sources}
    miner = FakeMiner(Extract(passages=[RELEVANT]), Extract(passages=[RELEVANT]))

    mine(model=miner, query="dental clinic count", sources=sources, bodies=bodies)

    assert len(miner.calls) == 2
    assert [call["tier"] for call in miner.calls] == [Tier.CHEAP, Tier.CHEAP]


def test_mining_asks_only_for_structured_output():
    # The cheap band promises structured output and throughput, nothing more.
    # Requiring reasoning here would exclude the models the band exists for.
    source = a_source()
    miner = FakeMiner(Extract(passages=[RELEVANT]))

    mine(model=miner, query="clinics", sources=[source], bodies={source.id: BODY})

    assert miner.calls[0]["requires"] == {Capability.STRUCTURED_OUTPUT}


def test_the_reading_keeps_the_selected_passage_and_drops_the_rest():
    source = a_source()
    miner = FakeMiner(Extract(passages=[RELEVANT]))

    mining = mine(model=miner, query="clinics", sources=[source], bodies={source.id: BODY})

    assert RELEVANT in mining.reading[source.id]
    assert BOILERPLATE not in mining.reading[source.id]


def test_a_passage_the_miner_did_not_copy_verbatim_is_not_trusted():
    # A paraphrasing miner is the failure that would matter: the strong model
    # would quote the paraphrase, and the quote would then fail verification
    # against the real page. Falling back to the full text costs tokens and
    # keeps the run honest, which is the right way round.
    source = a_source()
    miner = FakeMiner(Extract(passages=["roughly 200 thousand dental clinics in America"]))

    mining = mine(model=miner, query="clinics", sources=[source], bodies={source.id: BODY})

    assert mining.reading[source.id] == BODY
    assert mining.fell_back == [source.id]


def test_a_miner_that_finds_nothing_relevant_drops_the_source():
    # Distinct from the case above: no passages at all is a judgement that the
    # page is off-topic, and honouring it is the entire saving. Falling back
    # here would put all forty pages back in the prompt.
    source = a_source()
    miner = FakeMiner(Extract(passages=[]))

    mining = mine(model=miner, query="clinics", sources=[source], bodies={source.id: BODY})

    assert source.id not in mining.reading
    assert mining.skipped == [source.id]


def test_one_bad_passage_does_not_discard_the_good_ones():
    source = a_source()
    miner = FakeMiner(Extract(passages=[RELEVANT, "invented figure of 900,000 clinics"]))

    mining = mine(model=miner, query="clinics", sources=[source], bodies={source.id: BODY})

    assert RELEVANT in mining.reading[source.id]
    assert "900,000" not in mining.reading[source.id]
    assert mining.fell_back == []


def test_the_miner_is_shown_the_question_it_is_reading_for():
    # A miner reading without a question keeps whatever looks important in
    # general, which is how the relevant paragraph gets dropped.
    source = a_source()
    miner = FakeMiner(Extract(passages=[RELEVANT]))

    mine(model=miner, query="how many dental clinics", sources=[source], bodies={source.id: BODY})

    assert "how many dental clinics" in miner.calls[0]["user"]


def test_the_saving_is_reported_as_characters_kept_against_characters_read():
    source = a_source()
    miner = FakeMiner(Extract(passages=[RELEVANT]))

    mining = mine(model=miner, query="clinics", sources=[source], bodies={source.id: BODY})

    assert mining.read == len(BODY)
    assert mining.kept == len(RELEVANT)


def test_the_separators_between_passages_do_not_count_as_text_kept():
    # kept/read is a claim about how much of the page survived. The markers
    # inserted between passages are this system's own punctuation, not the
    # page's, and counting them would flatter the saving by a little in every
    # run and by more the more passages were kept.
    source = a_source()
    body = f"{RELEVANT} {BOILERPLATE} There are 50 states."
    miner = FakeMiner(Extract(passages=[RELEVANT, "There are 50 states."]))

    mining = mine(model=miner, query="clinics", sources=[source], bodies={source.id: body})

    assert mining.kept == len(RELEVANT) + len("There are 50 states.")

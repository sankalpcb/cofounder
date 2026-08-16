"""Signal Scout — spec section 4.7.

The failure mode is noise, so most of these tests are about what does *not*
reach the founder. A scout that surfaces everything it finds is the same
feature as no scout at all, two weeks later.
"""

import uuid
from datetime import datetime, timezone

import pytest

from founder.agents.contracts import SignalKind
from founder.agents.scout import (
    DraftEvent,
    DraftFit,
    DraftDigest,
    Scan,
    SignalScout,
)
from founder.agents.scout import CHANGE_FRAMINGS
from founder.memory.records import DeadIdea, FactKind, ProfileFact
from founder.memory.slice import MemorySlice
from founder.memory.store import InMemoryStore
from founder.models import Tier
from founder.tools.search import SearchResult

pytestmark = pytest.mark.tier1

FOUNDER = uuid.uuid4()
NOW = datetime(2026, 8, 16, tzinfo=timezone.utc)

RULE_CHANGE = (
    "From January the state dental board requires every practice to file "
    "sedation records electronically within 48 hours."
)


class FakeSearch:
    """Returns the same page for every framing, the way a real sweep would overlap."""

    def __init__(self, *results: SearchResult):
        self._results = list(results)
        self.queries: list[str] = []

    def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        return self._results


class FakeModel:
    """The cheap tier that scans pages, and the strong tier that scores fit."""

    def __init__(self, scan: Scan, digest: DraftDigest):
        self._scan = scan
        self._digest = digest
        self.scans: list[dict] = []
        self.fits: list[dict] = []

    def structured(self, **kwargs):
        if kwargs.get("schema") is Scan:
            self.scans.append(kwargs)
            return self._scan
        self.fits.append(kwargs)
        return self._digest


def a_fact(kind: FactKind = FactKind.SKILL, value: str = "built sedation record software") -> ProfileFact:
    return ProfileFact(
        id=uuid.uuid4(),
        founder_id=FOUNDER,
        kind=kind,
        value=value,
        confidence=0.9,
        source="stated_by_founder",
        observed_at=NOW,
    )


def a_page(body: str = RULE_CHANGE, url: str = "https://example.com/board") -> SearchResult:
    return SearchResult(url=url, title="Dental board notice", body=body)


def an_event(quote: str = "requires every practice to file sedation records electronically") -> Scan:
    return Scan(
        events=[
            DraftEvent(
                kind=SignalKind.REGULATORY,
                summary="the state dental board will require electronic sedation filings",
                quote=quote,
            )
        ]
    )


def a_fit(*, fit_score: float = 0.9, event: int = 1, founder_fact: int = 1) -> DraftDigest:
    return DraftDigest(
        fits=[
            DraftFit(
                event=event,
                founder_fact=founder_fact,
                why_you="they have already built the filing this rule now mandates",
                why_now="the rule takes effect in January",
                fit_score=fit_score,
            )
        ],
        confidence=0.7,
    )


def scout(search: FakeSearch, model: FakeModel) -> SignalScout:
    return SignalScout(search=search, model=model, store=InMemoryStore())


def test_a_scored_window_reaches_the_founder_with_the_fact_it_intersects():
    model = FakeModel(an_event(), a_fit())

    result = scout(FakeSearch(a_page()), model).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()])
    )

    assert len(result.digest.signals) == 1
    surfaced = result.digest.signals[0]
    assert surfaced.kind is SignalKind.REGULATORY
    assert surfaced.why_you.fact_value == "built sedation record software"


def test_a_window_below_the_fit_bar_is_buried_with_the_score_that_buried_it():
    model = FakeModel(an_event(), a_fit(fit_score=0.2))

    result = scout(FakeSearch(a_page()), model).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()])
    )

    assert result.digest.signals == []
    assert "0.20" in result.suppressed[0].suppressed_because


def test_the_ceiling_cuts_the_weakest_windows_rather_than_the_last_ones_listed():
    # A ceiling that dropped whatever the model happened to list last would be
    # a lottery. Spec section 4.7 calls it a ceiling, not a target.
    pages = [a_page(url=f"https://example.com/{n}", body=f"{RULE_CHANGE} ({n})") for n in range(4)]
    scan = Scan(
        events=[
            DraftEvent(
                kind=SignalKind.REGULATORY,
                summary="the state dental board will require electronic sedation filings",
                quote="requires every practice to file sedation records electronically",
            )
        ]
    )
    digest = DraftDigest(
        fits=[
            DraftFit(
                event=n + 1,
                founder_fact=1,
                why_you="they built the filing this mandates",
                why_now="January",
                fit_score=score,
            )
            for n, score in enumerate((0.7, 0.95, 0.8, 0.9))
        ],
        confidence=0.7,
    )

    result = scout(FakeSearch(*pages), FakeModel(scan, digest)).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()])
    )

    assert len(result.digest.signals) == 3
    assert [signal.fit_score for signal in result.digest.signals] == [0.95, 0.9, 0.8]
    assert result.suppressed[0].fit_score == 0.7


def test_signals_already_surfaced_earlier_in_the_week_use_up_the_ceiling():
    # The ceiling is per week, and a run that knew only about itself would
    # surface three every day. What earlier runs did arrives as an argument
    # because the specialist does not query the store.
    model = FakeModel(an_event(), a_fit())

    result = scout(FakeSearch(a_page()), model).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()]), remaining=0
    )

    assert result.digest.signals == []
    assert "ceiling" in result.suppressed[0].suppressed_because


def test_an_event_seen_in_an_earlier_run_never_surfaces_twice():
    first = scout(FakeSearch(a_page()), FakeModel(an_event(), a_fit())).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()])
    )
    assert first.digest.signals, "the first run has to surface it for the second to repeat it"

    again = scout(FakeSearch(a_page()), FakeModel(an_event(), a_fit())).scan(
        founder_id=FOUNDER,
        memory=MemorySlice(profile=[a_fact()]),
        seen={first.detected[0].content_hash},
    )

    assert again.digest.signals == []
    assert again.suppressed[0].suppressed_because == "already reported"


def test_the_dedup_key_survives_a_requote_with_different_spacing_and_case():
    from founder.agents.scout import content_hash

    assert content_hash(
        "https://example.com/board", "Requires every  practice to FILE records."
    ) == content_hash("https://example.com/board", "requires every practice to file records")


def test_a_window_into_an_idea_this_founder_killed_stays_buried():
    # Spec section 4.7: a killed idea suppresses signals unless the change
    # undoes the reason it was killed. The match is mechanical, because a
    # graveyard the model can talk its way past is a suggestion.
    memory = MemorySlice(
        profile=[a_fact()],
        dead_ideas=[
            DeadIdea(
                title="electronic sedation filings",
                kill_reason="practices file on paper and the board accepts it",
            )
        ],
    )

    result = scout(FakeSearch(a_page()), FakeModel(an_event(), a_fit())).scan(
        founder_id=FOUNDER, memory=memory
    )

    assert result.digest.signals == []
    assert "killed" in result.suppressed[0].suppressed_because


def test_a_killed_idea_reopens_when_the_fit_says_what_the_kill_reason_no_longer_covers():
    memory = MemorySlice(
        profile=[a_fact()],
        dead_ideas=[
            DeadIdea(
                title="electronic sedation filings",
                kill_reason="practices file on paper and the board accepts it",
            )
        ],
    )
    digest = DraftDigest(
        fits=[
            DraftFit(
                event=1,
                founder_fact=1,
                why_you="they built the filing this mandates",
                why_now="the rule takes effect in January",
                fit_score=0.9,
                revives=1,
                kill_reason_no_longer_holds="the board stops accepting paper in January",
            )
        ],
        confidence=0.8,
    )

    result = scout(FakeSearch(a_page()), FakeModel(an_event(), digest)).scan(
        founder_id=FOUNDER, memory=memory
    )

    assert len(result.digest.signals) == 1


def test_naming_a_killed_idea_without_saying_what_changed_does_not_reopen_it():
    # Otherwise reviving costs a single integer, and every buried idea comes
    # back the first week something adjacent happens.
    memory = MemorySlice(
        profile=[a_fact()],
        dead_ideas=[
            DeadIdea(
                title="electronic sedation filings",
                kill_reason="practices file on paper and the board accepts it",
            )
        ],
    )
    digest = DraftDigest(
        fits=[
            DraftFit(
                event=1,
                founder_fact=1,
                why_you="they built the filing this mandates",
                why_now="January",
                fit_score=0.9,
                revives=1,
            )
        ],
        confidence=0.8,
    )

    result = scout(FakeSearch(a_page()), FakeModel(an_event(), digest)).scan(
        founder_id=FOUNDER, memory=memory
    )

    assert result.digest.signals == []


def test_an_event_whose_quote_is_not_in_the_page_is_dropped_before_it_is_scored():
    model = FakeModel(an_event(quote="the board will fine practices $5,000 a filing"), a_fit())

    result = scout(FakeSearch(a_page()), model).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()])
    )

    assert result.digest.signals == []
    assert result.dropped
    assert model.fits == [], "an unquotable event should never reach the expensive tier"


def test_an_event_the_fit_pass_left_out_is_recorded_rather_than_forgotten():
    # Omission is how the prompt asks the model to say "not for this founder".
    # A quiet week has to be able to say what it decided against.
    model = FakeModel(an_event(), DraftDigest(fits=[], confidence=0.3))

    result = scout(FakeSearch(a_page()), model).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()])
    )

    assert result.digest.signals == []
    assert len(result.suppressed) == 1
    assert "did not tie it" in result.suppressed[0].suppressed_because


def test_a_fit_citing_a_founder_fact_that_does_not_exist_loses_that_event_only():
    # The lesson the live suite taught the Critic: an out-of-range integer is
    # perfectly expressible, and losing the week's digest to one is the wrong
    # price.
    pages = [a_page(url=f"https://example.com/{n}", body=f"{RULE_CHANGE} ({n})") for n in range(2)]
    digest = DraftDigest(
        fits=[
            DraftFit(
                event=1,
                founder_fact=9,
                why_you="a fact nobody has",
                why_now="January",
                fit_score=0.9,
            ),
            DraftFit(
                event=2,
                founder_fact=1,
                why_you="they built the filing this mandates",
                why_now="January",
                fit_score=0.9,
            ),
        ],
        confidence=0.7,
    )

    result = scout(FakeSearch(*pages), FakeModel(an_event(), digest)).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()])
    )

    assert len(result.digest.signals) == 1
    assert any("cited fact 9" in dropped for dropped in result.dropped)


def test_a_page_returned_by_several_framings_is_read_once():
    # The framings overlap by design, and paying the cheap tier per duplicate
    # is the saving the scan/fit split exists to make.
    model = FakeModel(an_event(), a_fit())

    result = scout(FakeSearch(a_page()), model).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()])
    )

    assert len(model.scans) == 1
    assert result.scanned == 1


def test_the_sweep_asks_one_query_per_signal_kind():
    search = FakeSearch(a_page())

    scout(search, FakeModel(an_event(), a_fit())).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()])
    )

    assert len(search.queries) == len(CHANGE_FRAMINGS)
    assert all("built sedation record software" in query for query in search.queries)


def test_pages_are_scanned_on_the_cheap_tier_and_scored_on_the_strong_one():
    # Spec section 5: cheap scan, strong fit-match. Reading is bulk work and
    # judging which of forty events matters to one founder is not.
    model = FakeModel(an_event(), a_fit())

    scout(FakeSearch(a_page()), model).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()])
    )

    assert model.scans[0]["tier"] is Tier.CHEAP
    assert model.fits[0]["tier"] is Tier.STRONG


def test_a_sweep_that_finds_nothing_returns_a_silent_digest_rather_than_raising():
    # Every other specialist raises when search comes back empty, because it
    # was answering a question. This one was started by a clock.
    model = FakeModel(an_event(), a_fit())

    result = scout(FakeSearch(), model).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()])
    )

    assert result.digest.signals == []
    assert result.scanned == 0
    assert model.fits == [], "nothing was found, so nothing should have been scored"


def test_an_event_already_seen_never_reaches_the_expensive_tier():
    # Dedup after scoring is dedup that has already been paid for. Worse, the
    # run then reports it as a fit judgement — a repeat of last week's news
    # comes back as "not tied to anything about this founder", which is a
    # different and untrue statement.
    first = scout(FakeSearch(a_page()), FakeModel(an_event(), a_fit())).scan(
        founder_id=FOUNDER, memory=MemorySlice(profile=[a_fact()])
    )

    model = FakeModel(an_event(), a_fit())
    again = scout(FakeSearch(a_page()), model).scan(
        founder_id=FOUNDER,
        memory=MemorySlice(profile=[a_fact()]),
        seen={first.detected[0].content_hash},
    )

    assert model.fits == [], "an event already decided about should not be re-scored"
    assert [event.suppressed_because for event in again.suppressed] == ["already reported"]


def test_the_sweep_has_a_framing_for_every_kind_of_window():
    # The framings claim to be one per signal kind. A kind with no framing is a
    # window nothing is looking for, and the taxonomy would say otherwise.
    assert len(CHANGE_FRAMINGS) == len(SignalKind)

"""The scheduled run — spec section 4.7's cron trigger.

Signal Scout is the one specialist nobody asks for. That makes this module the
place where the two things a stateless scout cannot know are worked out from
the store: what has already been seen, and how much of this week's ceiling is
left.
"""

import uuid
from datetime import datetime, timedelta, timezone

import pytest

from founder.agents.contracts import (
    WEEKLY_SIGNAL_CEILING,
    Citation,
    FoundersEdge,
    SignalDigest,
    SignalKind,
    Source,
    SurfacedSignal,
)
from founder.agents.scout import Detected, ScoutResult
from founder.memory.records import SignalStatus
from founder.memory.store import InMemoryStore
from founder.orchestrator.scheduled import ScoutRun

pytestmark = pytest.mark.tier1

NOW = datetime(2026, 8, 16, tzinfo=timezone.utc)


class FakeScout:
    """Returns a prepared result, and records what it was told about the week."""

    def __init__(self, *detected: Detected):
        self._detected = list(detected)
        self.calls: list[dict] = []

    def scan(self, **kwargs) -> ScoutResult:
        self.calls.append(kwargs)
        source = Source(id=uuid.uuid4(), url="https://example.com/x", fetched_at=NOW)
        signals = [
            SurfacedSignal(
                kind=event.kind,
                summary=event.summary,
                why_now="the rule takes effect in January",
                why_you=FoundersEdge(
                    fact_id=uuid.uuid4(),
                    fact_value="built sedation record software",
                    why="they have shipped this filing",
                ),
                citation=Citation(source_id=source.id, quote="requires electronic filing"),
                fit_score=event.fit_score,
            )
            for event in self._detected
            if event.surfaced
        ]
        return ScoutResult(
            digest=SignalDigest(
                findings=[], sources=[source], confidence=0.6, signals=signals
            ),
            detected=self._detected,
            scanned=4,
        )


def an_event(*, summary: str = "the board will require electronic filings", **kwargs) -> Detected:
    return Detected(
        kind=SignalKind.REGULATORY,
        summary=summary,
        content_hash=kwargs.pop("content_hash", summary),
        fit_score=kwargs.pop("fit_score", 0.9),
        **kwargs,
    )


def test_a_surfaced_signal_is_written_down_and_marked_surfaced():
    store = InMemoryStore()
    founder = store.ensure_founder("me")

    ScoutRun(scout=FakeScout(an_event()), store=store).run(founder_id=founder, now=NOW)

    stored = store.signals(founder)
    assert [signal.status for signal in stored] == [SignalStatus.SURFACED]
    assert stored[0].surfaced_at == NOW


def test_a_buried_signal_is_stored_as_suppressed_so_it_is_never_found_twice():
    # Spec section 4.7: signals below threshold are stored with
    # status='suppressed' and never surfaced. Storing them is what makes the
    # dedup work on the next run.
    store = InMemoryStore()
    founder = store.ensure_founder("me")
    buried = an_event(fit_score=0.2, suppressed_because="fit 0.20 is below the 0.60 bar")

    ScoutRun(scout=FakeScout(buried), store=store).run(founder_id=founder, now=NOW)

    stored = store.signals(founder)
    assert [signal.status for signal in stored] == [SignalStatus.SUPPRESSED]
    assert stored[0].surfaced_at is None


def test_what_earlier_runs_already_surfaced_is_subtracted_from_this_week_s_ceiling():
    store = InMemoryStore()
    founder = store.ensure_founder("me")
    ScoutRun(scout=FakeScout(an_event()), store=store).run(founder_id=founder, now=NOW)

    scout = FakeScout()
    ScoutRun(scout=scout, store=store).run(founder_id=founder, now=NOW + timedelta(days=1))

    assert scout.calls[0]["remaining"] == WEEKLY_SIGNAL_CEILING - 1


def test_a_signal_surfaced_more_than_a_week_ago_no_longer_uses_up_the_ceiling():
    store = InMemoryStore()
    founder = store.ensure_founder("me")
    ScoutRun(scout=FakeScout(an_event()), store=store).run(founder_id=founder, now=NOW)

    scout = FakeScout()
    ScoutRun(scout=scout, store=store).run(founder_id=founder, now=NOW + timedelta(days=8))

    assert scout.calls[0]["remaining"] == WEEKLY_SIGNAL_CEILING


def test_every_hash_the_store_holds_is_handed_to_the_scout_as_already_seen():
    # Including the suppressed ones: an event buried for a weak fit last week
    # is the same event this week, and re-scoring it is how a feature becomes
    # repetitive.
    store = InMemoryStore()
    founder = store.ensure_founder("me")
    buried = an_event(content_hash="abc123", suppressed_because="fit too low")
    ScoutRun(scout=FakeScout(buried), store=store).run(founder_id=founder, now=NOW)

    scout = FakeScout()
    ScoutRun(scout=scout, store=store).run(founder_id=founder, now=NOW + timedelta(days=1))

    assert scout.calls[0]["seen"] == {"abc123"}


def test_how_many_pages_to_pull_per_query_reaches_the_scout():
    # An option the CLI accepts and then drops is worse than no option: the
    # founder turns a knob and nothing moves.
    store = InMemoryStore()
    founder = store.ensure_founder("me")
    scout = FakeScout()

    ScoutRun(scout=scout, store=store, per_query=2).run(founder_id=founder, now=NOW)

    assert scout.calls[0]["per_query"] == 2


# -- what a sweep says about itself -------------------------------------------


def test_a_sweep_is_traced_as_one_run_with_its_stages(tracer):
    store = InMemoryStore()
    founder = store.ensure_founder("f")

    ScoutRun(scout=FakeScout(an_event()), store=store, tracer=tracer).run(
        founder_id=founder, now=NOW
    )

    assert tracer.names() == ["scout sweep", "assemble slice", "scan", "record signals"]


def test_a_sweep_is_filed_under_the_day_it_swept(tracer):
    # A sweep has no idea to belong to. The date is what groups a sweep with
    # the re-run that follows it when something looked wrong.
    store = InMemoryStore()
    founder = store.ensure_founder("f")

    ScoutRun(scout=FakeScout(an_event()), store=store, tracer=tracer).run(
        founder_id=founder, now=NOW
    )

    assert tracer.observations[0].metadata["session_id"] == NOW.date().isoformat()


def test_the_sweep_records_what_it_found_and_what_ceiling_was_left(tracer):
    # A sweep that surfaced nothing because it found nothing and one that
    # surfaced nothing because the ceiling was spent are different runs, and
    # the trace has to be able to tell them apart.
    store = InMemoryStore()
    founder = store.ensure_founder("f")

    ScoutRun(scout=FakeScout(an_event()), store=store, tracer=tracer).run(
        founder_id=founder, now=NOW
    )

    output = tracer.observations[0].output
    assert output["detected"] == 1
    assert "remaining" in output

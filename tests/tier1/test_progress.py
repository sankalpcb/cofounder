"""The loading indicator, against a fake stream and a fake tracer.

Two things are worth asserting and neither is "it spins". A spinner that
appears for an operation which takes four milliseconds is noise, and
`tracer.step` wraps plenty of those — so the delay before the first frame is
the design, not a nicety. And a spinner bolted onto the tracer must not cost
the tracer its actual job: every call still has to reach the real one, or the
price of the animation is silently losing every trace.
"""

import time

import pytest

from founder.orchestrator.progress import (
    FRAMES,
    THINKING,
    ProgressTracer,
    Spinner,
    frame_at,
    label_for,
)

pytestmark = pytest.mark.tier1


class FakeStream:
    def __init__(self, *, tty: bool = True) -> None:
        self.written: list[str] = []
        self._tty = tty

    def write(self, text: str) -> None:
        self.written.append(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return self._tty

    def text(self) -> str:
        return "".join(self.written)


def quick(stream: FakeStream) -> Spinner:
    """A spinner whose delay and interval are short enough to test against."""
    return Spinner(stream, delay=0.01, interval=0.01)


# -- when a frame is due ----------------------------------------------------


def test_nothing_is_due_before_the_delay_has_passed():
    # `tracer.step` wraps "assemble slice" and "file evidence" as well as
    # network calls. Those finish in milliseconds, and a spinner that flashes
    # on each one is worse than no spinner.
    assert frame_at(0.0, delay=0.3, interval=0.1) is None
    assert frame_at(0.29, delay=0.3, interval=0.1) is None


def test_a_frame_is_due_once_the_wait_is_long_enough_to_notice():
    assert frame_at(0.3, delay=0.3, interval=0.1) == FRAMES[0]


def test_the_frames_advance_and_wrap():
    # Sampled mid-interval rather than on the boundaries: which frame is due at
    # exactly one interval is a floating-point coin toss and does not matter,
    # while the order and the wrap do.
    at = [
        frame_at(0.3 + 0.1 * (n + 0.5), delay=0.3, interval=0.1)
        for n in range(len(FRAMES) + 1)
    ]

    assert at[: len(FRAMES)] == list(FRAMES)
    assert at[len(FRAMES)] == FRAMES[0], "the animation must loop rather than run out"


# -- what reaches the terminal ---------------------------------------------


def test_a_pipe_is_never_animated():
    # Redirected output is read by a program or a log, and neither wants a
    # carriage return per tenth of a second.
    stream = FakeStream(tty=False)

    with quick(stream).during("Thinking"):
        time.sleep(0.05)

    assert stream.written == []


def test_an_operation_that_finishes_quickly_draws_nothing():
    stream = FakeStream()

    with quick(stream).during("Thinking"):
        pass

    assert stream.written == []


def test_a_slow_operation_shows_its_label():
    stream = FakeStream()

    with quick(stream).during("Reading the page"):
        time.sleep(0.08)

    assert "Reading the page" in stream.text()
    assert any(frame in stream.text() for frame in FRAMES)


def test_the_line_is_cleared_on_the_way_out():
    # Whatever comes next prints from a clean line, rather than after the
    # tail of a spinner nobody can erase any more.
    stream = FakeStream()

    with quick(stream).during("Thinking"):
        time.sleep(0.08)

    assert stream.written[-1].endswith("\r")
    assert stream.written[-1].strip("\r ") == ""


def test_a_nested_operation_does_not_start_a_second_spinner():
    # `step("research")` contains a search step and several generations. Two
    # spinners on one line is one spinner and some rubble.
    stream = FakeStream()
    spinner = quick(stream)

    with spinner.during("Researching"):
        with spinner.during("Searching the web"):
            time.sleep(0.08)

    assert "Researching" in stream.text()
    assert "Searching the web" not in stream.text()


# -- the label a founder reads ---------------------------------------------


def test_provider_jargon_is_translated():
    # "tavily extract" is the name the trace wants. It is not a sentence to
    # show someone waiting on their own LinkedIn profile.
    assert label_for("tavily extract") == "Reading the page"
    assert label_for("tavily search") == "Searching the web"


def test_an_unaliased_step_uses_its_own_name():
    assert label_for("research") == "Research"


# -- the tracer it wraps ---------------------------------------------------


class SpyTracer:
    """Records that it was called, and yields a span that records updates."""

    def __init__(self) -> None:
        self.opened: list[tuple[str, str]] = []
        self.flushed = 0

    class _Span:
        def __init__(self) -> None:
            self.updates: list[dict] = []

        def update(self, **fields) -> None:
            self.updates.append(fields)

    def _open(self, kind: str, name: str):
        from contextlib import contextmanager

        @contextmanager
        def opened():
            self.opened.append((kind, name))
            yield self._Span()

        return opened()

    def run(self, name, **kwargs):
        return self._open("run", name)

    def step(self, name, **kwargs):
        return self._open("step", name)

    def generation(self, name, **kwargs):
        return self._open("generation", name)

    def flush(self) -> None:
        self.flushed += 1


class SpySpinner:
    def __init__(self) -> None:
        self.labels: list[str] = []

    def during(self, label: str):
        from contextlib import contextmanager

        @contextmanager
        def spun():
            self.labels.append(label)
            yield

        return spun()


def test_every_call_still_reaches_the_real_tracer():
    # The whole point of wrapping rather than replacing. A spinner bought at
    # the price of the traces would be a bad trade made invisibly.
    inner, spinner = SpyTracer(), SpySpinner()
    tracer = ProgressTracer(inner, spinner)

    with tracer.run("founder onboard"):
        with tracer.step("tavily extract"):
            pass
        with tracer.generation("Extraction", model="m", input=[]):
            pass
    tracer.flush()

    assert inner.opened == [
        ("run", "founder onboard"),
        ("step", "tavily extract"),
        ("generation", "Extraction"),
    ]
    assert inner.flushed == 1


def test_a_run_is_not_spun_because_it_spans_the_founders_own_typing():
    inner, spinner = SpyTracer(), SpySpinner()

    with ProgressTracer(inner, spinner).run("founder onboard"):
        pass

    assert spinner.labels == []


def test_a_step_spins_under_its_translated_label():
    inner, spinner = SpyTracer(), SpySpinner()

    with ProgressTracer(inner, spinner).step("tavily extract"):
        pass

    assert spinner.labels == ["Reading the page"]


def test_a_generation_spins_without_naming_the_schema_it_is_filling():
    # The generation's name is the pydantic class. "Extraction" tells a
    # founder nothing about what the wait is for.
    inner, spinner = SpyTracer(), SpySpinner()

    with ProgressTracer(inner, spinner).generation("Extraction", model="m", input=[]):
        pass

    assert spinner.labels == [THINKING]


def test_the_span_the_real_tracer_yields_is_the_one_the_caller_gets():
    # Agents call `step.update(output=...)`. A wrapper that yielded its own
    # object would swallow every one of those.
    inner, spinner = SpyTracer(), SpySpinner()

    with ProgressTracer(inner, spinner).step("research") as span:
        span.update(output={"findings": 3})

    assert span.updates == [{"output": {"findings": 3}}]

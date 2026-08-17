"""Telling the founder that something is happening.

The interview alternates between two waits, and only one of them looks like a
wait. Typing an answer is obviously the founder's turn; what follows — a model
call, and after the link question a page fetch and a model call per page — is
several seconds of a terminal that has stopped saying anything. A founder who
has just pasted a URL and sees nothing cannot tell a slow fetch from a hung
program, and the reasonable thing to do about a hung program is kill it.

Terminal mechanics live here rather than in ``cli.py`` for the same reason
``prompt.py`` exists: that module is wiring and presentation, and a background
thread writing carriage returns is a third thing.

The delay before the first frame is the part that matters. ``tracer.step``
wraps "assemble slice" and "file evidence" alongside "tavily extract", and
those finish in milliseconds — so a spinner drawn the instant a step opens
would flash on every command and mean nothing. Waiting a third of a second
first means fast work stays silent without anyone maintaining a list of which
operations are slow.
"""

import sys
import threading
import time
from contextlib import contextmanager
from typing import Iterator, Protocol

#: Braille dots: one cell wide, so erasing is one column, and available in
#: every font a terminal is likely to be using.
FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

#: How long an operation must run before it is worth mentioning. Long enough
#: that local work never draws, short enough that a founder waiting on the
#: network is told inside the window where they are still just waiting.
DELAY = 0.3

#: Time between frames. Fast enough to read as motion.
INTERVAL = 0.1

#: What a model call is called. The tracer names a generation after the schema
#: it is filling — "Extraction", "ResearchDossier" — which is the right name
#: for a trace and no name at all for a founder.
THINKING = "Thinking"

#: Step names that are provider jargon rather than English. Anything absent
#: describes itself well enough.
STEP_LABELS = {
    "tavily extract": "Reading the page",
    "tavily search": "Searching the web",
}


def label_for(step: str) -> str:
    """What to show a founder while ``step`` is open."""
    return STEP_LABELS.get(step, step.capitalize())


def frame_at(elapsed: float, *, delay: float = DELAY, interval: float = INTERVAL) -> str | None:
    """The frame due after ``elapsed`` seconds, or None while it is too soon.

    Pulled out of the thread because the rule it encodes — nothing before the
    delay, and loop forever after it — is the whole of the behaviour worth
    testing, and testing it through a thread means testing it through a sleep.
    """
    if elapsed < delay:
        return None
    return FRAMES[int((elapsed - delay) / interval) % len(FRAMES)]


class Spinner:
    """One line of animation, on the terminal, while something slow happens.

    Draws nothing when the stream is not a terminal: redirected output is read
    by a program, a log or a test, and none of them want a carriage return ten
    times a second.

    Nesting is counted rather than stacked. ``step("research")`` contains a
    search step and several generations, and the outermost of those owns the
    line — two spinners on one line is one spinner and some rubble.
    """

    def __init__(self, stream=None, *, delay: float = DELAY, interval: float = INTERVAL) -> None:
        self._stream = stream if stream is not None else sys.stderr
        self._delay = delay
        self._interval = interval
        self._depth = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._width = 0

    @contextmanager
    def during(self, label: str) -> Iterator[None]:
        """Animate ``label`` until the block finishes."""
        self._enter(label)
        try:
            yield
        finally:
            self._leave()

    def _enter(self, label: str) -> None:
        self._depth += 1
        if self._depth > 1 or not self._enabled():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._animate, args=(label,), daemon=True)
        self._thread.start()

    def _leave(self) -> None:
        self._depth -= 1
        if self._depth > 0 or self._thread is None:
            return
        self._stop.set()
        # Joined rather than abandoned: the erase has to happen before whatever
        # prints next, and a daemon thread racing a print is the artefact this
        # whole module exists to avoid.
        self._thread.join()
        self._thread = None
        self._erase()

    def _enabled(self) -> bool:
        isatty = getattr(self._stream, "isatty", None)
        return bool(isatty and isatty())

    def _animate(self, label: str) -> None:
        started = time.monotonic()
        while not self._stop.is_set():
            frame = frame_at(
                time.monotonic() - started, delay=self._delay, interval=self._interval
            )
            if frame is not None:
                self._draw(f"{frame} {label}")
            # Waits on the stop event rather than sleeping, so leaving the
            # block returns immediately instead of at the end of a frame.
            self._stop.wait(self._interval)

    def _draw(self, text: str) -> None:
        self._width = max(self._width, len(text))
        self._stream.write("\r" + text)
        self._stream.flush()

    def _erase(self) -> None:
        if not self._width:
            return
        self._stream.write("\r" + " " * self._width + "\r")
        self._stream.flush()
        self._width = 0


class _Spins(Protocol):
    def during(self, label: str): ...


class ProgressTracer:
    """A tracer that also says what it is waiting on.

    Wraps rather than replaces: every call reaches the real tracer unchanged,
    and the span it yields is the one the caller gets, because agents call
    ``step.update(output=...)`` on it.

    ``run`` is deliberately not animated. A run spans a whole command, and for
    the interview that includes every second the founder spends typing — a
    spinner through that would be claiming the program is busy when it is
    waiting.
    """

    def __init__(self, inner, spinner: _Spins | None = None) -> None:
        self._inner = inner
        self._spinner = spinner if spinner is not None else Spinner()

    def run(self, name: str, **kwargs):
        return self._inner.run(name, **kwargs)

    @contextmanager
    def step(self, name: str, **kwargs):
        with self._spinner.during(label_for(name)), self._inner.step(name, **kwargs) as span:
            yield span

    @contextmanager
    def generation(self, name: str, **kwargs):
        with self._spinner.during(THINKING), self._inner.generation(name, **kwargs) as gen:
            yield gen

    def flush(self) -> None:
        self._inner.flush()

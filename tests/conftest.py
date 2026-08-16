"""Load .env for tests that need real credentials or a database.

Only the ``db`` and ``live`` tiers read anything from here; tiers 1-3 run with
an empty environment by design.

Also the guard that keeps the hand-labelled corpus clean. See
``corpus_stays_out_of_the_repo``.
"""

import os
from dataclasses import dataclass, field
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from founder.evals import labels
from founder.telemetry import Usage

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


@dataclass
class Observation:
    """One span as a test can see it."""

    kind: str
    name: str
    depth: int
    model: str | None = None
    input: Any = None
    output: Any = None
    usage: Usage | None = None
    metadata: dict = field(default_factory=dict)


class RecordingSpan:
    def __init__(self, observation: Observation) -> None:
        self.observation = observation

    def update(self, *, output: Any = None, usage: Usage | None = None, metadata=None) -> None:
        if output is not None:
            self.observation.output = output
        if usage is not None:
            self.observation.usage = usage
        if metadata:
            self.observation.metadata.update(metadata)


class RecordingTracer:
    """A tracer that keeps the span tree in a list, so tests can assert on it.

    Depth rather than nested children: what the tests care about is that a
    generation opened deep inside an agent came out under the step the
    orchestrator opened, and a flat list with a depth column says that as
    directly as a tree does and is far easier to assert against.
    """

    def __init__(self) -> None:
        self.observations: list[Observation] = []
        self.flushed = 0
        self._depth = 0

    @contextmanager
    def _record(self, kind: str, name: str, **fields):
        observation = Observation(kind=kind, name=name, depth=self._depth, **fields)
        self.observations.append(observation)
        self._depth += 1
        try:
            yield RecordingSpan(observation)
        finally:
            self._depth -= 1

    def run(self, name, *, input=None, user_id=None, session_id=None, metadata=None):
        return self._record(
            "run",
            name,
            input=input,
            metadata={"user_id": user_id, "session_id": session_id, **(metadata or {})},
        )

    def step(self, name, *, input=None, metadata=None):
        return self._record("step", name, input=input, metadata=dict(metadata or {}))

    def generation(self, name, *, model, input, metadata=None):
        return self._record(
            "generation", name, model=model, input=input, metadata=dict(metadata or {})
        )

    def flush(self) -> None:
        self.flushed += 1

    def names(self, kind: str | None = None) -> list[str]:
        return [o.name for o in self.observations if kind is None or o.kind == kind]


@pytest.fixture
def tracer() -> RecordingTracer:
    return RecordingTracer()


@pytest.fixture(autouse=True)
def corpus_stays_out_of_the_repo(tmp_path, monkeypatch):
    """Point the default label corpus somewhere disposable, for every test.

    Autouse and unconditional, because the failure it prevents is silent and
    expensive. ``founder ideate`` collects its proposals for tier-4 labelling,
    so a CLI test that exercises that command writes fixture text into the
    real ``calibration/`` directory — and fixture text sitting in the corpus
    is text somebody will eventually hand-label, which opens a gate that is
    supposed to open on twenty judgements about real output.

    A test that means to exercise the corpus passes its own ``tmp_path`` and
    is unaffected by this.
    """
    monkeypatch.setattr(labels, "DEFAULT_ROOT", tmp_path / "calibration")


def _load_env_file() -> None:
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        # A real exported variable wins over the file, so a one-off override on
        # the command line does what it looks like it does.
        os.environ.setdefault(key.strip(), value.strip())


_load_env_file()

"""What the system is allowed to say about its own runs.

Section 2 of the spec forbids a provider SDK outside ``models/``. The reasoning
was never specific to model vendors — a vendor's shapes spread through a
codebase by being convenient, and by the time swapping one is worth doing it is
no longer possible. Tracing spreads the same way and faster, because it wants
to be everywhere by nature, so the same rule holds here: every observation goes
through this port, and no observability SDK is imported outside this package.

Three verbs, because the system has exactly three things worth telling apart: a
whole run, a step within it, and a call to a model. A tool call is a step; it
does not need a fourth verb to be legible in a trace.
"""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Mapping, Protocol


@dataclass(frozen=True)
class Usage:
    """What a model call spent.

    Ours rather than the vendor's mapping. Passing a backend's own usage shape
    through the port would mean every call site was writing that backend's
    schema while nominally talking to this one, which is a seam on paper only.
    """

    input_tokens: int
    output_tokens: int


class Span(Protocol):
    """A unit of work in progress. Closed by leaving its ``with`` block."""

    def update(
        self, *, output: Any = None, metadata: Mapping[str, Any] | None = None
    ) -> None: ...


class Generation(Span, Protocol):
    """A model call, which is a span that also spent tokens."""

    def update(
        self,
        *,
        output: Any = None,
        usage: Usage | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None: ...


class Tracer(Protocol):
    def run(
        self,
        name: str,
        *,
        input: Any = None,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[Span]:
        """Open the root of a trace. One per command."""
        ...

    def step(
        self, name: str, *, input: Any = None, metadata: Mapping[str, Any] | None = None
    ) -> AbstractContextManager[Span]:
        """Open a stage within a run: an agent, a tool call, a memory pass."""
        ...

    def generation(
        self,
        name: str,
        *,
        model: str,
        input: Any,
        metadata: Mapping[str, Any] | None = None,
    ) -> AbstractContextManager[Generation]:
        """Open a model call."""
        ...

    def flush(self) -> None:
        """Send anything buffered. Called before a short-lived process exits."""
        ...

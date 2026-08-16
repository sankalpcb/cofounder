"""Tracing turned off, which is how the system runs by default.

This is the default argument everywhere a tracer is accepted, so an untraced
run is the ordinary path rather than a degraded one. Call sites open spans and
update them unconditionally; a null span that refused an update would make
every one of those call sites conditional on tracing being configured, which is
the clutter the port exists to avoid.

Stdlib only, on purpose: tiers 1-3 run with no secrets, no network and no
observability SDK, and they get that from this module being what they load.
"""

from contextlib import contextmanager
from typing import Any, Iterator, Mapping


class _NullSpan:
    """Accepts everything, records nothing."""

    def update(
        self,
        *,
        output: Any = None,
        usage: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        return None


_SPAN = _NullSpan()


class NullTracer:
    """A tracer that does nothing, cheaply."""

    @contextmanager
    def run(
        self,
        name: str,
        *,
        input: Any = None,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[_NullSpan]:
        yield _SPAN

    @contextmanager
    def step(
        self, name: str, *, input: Any = None, metadata: Mapping[str, Any] | None = None
    ) -> Iterator[_NullSpan]:
        yield _SPAN

    @contextmanager
    def generation(
        self,
        name: str,
        *,
        model: str,
        input: Any,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[_NullSpan]:
        yield _SPAN

    def flush(self) -> None:
        return None

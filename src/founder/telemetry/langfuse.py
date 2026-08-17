"""The Langfuse adapter, and the only file that knows Langfuse exists.

Two things are load-bearing here.

**The SDK is imported inside ``build``, not at module scope.** Tiers 1-3 run
with no secrets, no network and no observability SDK, and importing at the top
would take that away from anyone who merely imports this module — including the
tests that check the adapter's failure behaviour, which is behaviour worth
testing precisely on a machine where nothing is installed. The client is
injected the same way litellm is injected into ``ModelClient``, for the same
reason.

**Every call into the SDK is guarded.** Observability never takes down a run.
The stack is self-hosted and six containers deep, so it will be down sometimes,
and losing a research run because ClickHouse did not come up would be an absurd
trade. The first failure says so once and the adapter goes quiet for the rest
of the process: a warning per model call would bury the run's actual output,
which is the thing the founder is there to read.
"""

import sys
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Mapping

from founder.telemetry.null import _NullSpan
from founder.telemetry.tracer import Usage

#: Where a self-hosted stack answers by default. See docker-compose.langfuse.yml.
DEFAULT_HOST = "http://localhost:3000"

_QUIET = _NullSpan()


class LangfuseTracer:
    """Writes the span tree to Langfuse, and never lets that matter."""

    def __init__(
        self,
        *,
        client: Any,
        propagate: Callable[..., Any] | None = None,
    ) -> None:
        self._client = client
        self._propagate = propagate
        self._disabled = False

    @classmethod
    def build(cls, *, public_key: str, secret_key: str, host: str = DEFAULT_HOST) -> "LangfuseTracer":
        """Construct against a real Langfuse. The one place the SDK is named."""
        try:
            from langfuse import Langfuse, propagate_attributes
        except ImportError as exc:  # pragma: no cover - depends on what is installed
            raise ImportError(
                "tracing needs the langfuse SDK, which is an optional dependency: "
                "install it with `uv sync --extra observability`"
            ) from exc

        return cls(
            client=Langfuse(public_key=public_key, secret_key=secret_key, base_url=host),
            propagate=propagate_attributes,
        )

    # -- the port ------------------------------------------------------------

    @contextmanager
    def run(
        self,
        name: str,
        *,
        input: Any = None,
        user_id: str | None = None,
        session_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[Any]:
        with self._observe(as_type="span", name=name, input=input, metadata=metadata) as span:
            with self._identify(user_id, session_id):
                yield span

    @contextmanager
    def step(
        self, name: str, *, input: Any = None, metadata: Mapping[str, Any] | None = None
    ) -> Iterator[Any]:
        with self._observe(as_type="span", name=name, input=input, metadata=metadata) as span:
            yield span

    @contextmanager
    def generation(
        self,
        name: str,
        *,
        model: str,
        input: Any,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[Any]:
        with self._observe(
            as_type="generation", name=name, model=model, input=input, metadata=metadata
        ) as span:
            yield span

    def flush(self) -> None:
        if self._disabled:
            return
        try:
            self._client.flush()
        except Exception as exc:
            self._disable(exc)

    # -- the guard -----------------------------------------------------------

    @contextmanager
    def _observe(self, **fields: Any) -> Iterator[Any]:
        """Open one observation, or quietly open nothing."""
        if self._disabled:
            yield _QUIET
            return

        try:
            opened = self._client.start_as_current_observation(
                **{key: value for key, value in fields.items() if value is not None}
            )
            observation = opened.__enter__()
        except Exception as exc:
            self._disable(exc)
            yield _QUIET
            return

        try:
            yield _Observation(observation, self)
        except BaseException as raised:
            # The caller's failure is the caller's. Closing the span must not
            # replace it with a telemetry error on the way out.
            self._close(opened, raised)
            raise
        else:
            self._close(opened, None)

    @contextmanager
    def _identify(self, user_id: str | None, session_id: str | None) -> Iterator[None]:
        """Attach who this run belongs to, so everything nested inherits it."""
        attributes = {
            key: value
            for key, value in (("user_id", user_id), ("session_id", session_id))
            if value is not None
        }
        if not attributes or self._propagate is None or self._disabled:
            yield
            return

        # Entered by hand rather than with a `with`, for the reason `_observe`
        # does the same: a `with` around the yield cannot tell a propagate that
        # failed from a caller that failed, and would catch both. Catching the
        # caller's exception here disables telemetry for something that was
        # never its fault, and — because a contextmanager may not yield again
        # after being thrown into — replaces the run's real error with
        # RuntimeError("generator didn't stop after throw()").
        try:
            propagated = self._propagate(**attributes)
            propagated.__enter__()
        except Exception as exc:
            self._disable(exc)
            yield
            return

        try:
            yield
        except BaseException as raised:
            self._close(propagated, raised)
            raise
        else:
            self._close(propagated, None)

    def _close(self, opened: Any, raised: BaseException | None) -> None:
        try:
            if raised is None:
                opened.__exit__(None, None, None)
            else:
                opened.__exit__(type(raised), raised, raised.__traceback__)
        except Exception as exc:
            self._disable(exc)

    def _disable(self, exc: Exception) -> None:
        """Say it once, then stop trying."""
        if self._disabled:
            return
        self._disabled = True
        print(f"telemetry disabled: {exc}", file=sys.stderr)


class _Observation:
    """One live observation, translated on the way out."""

    def __init__(self, observation: Any, tracer: LangfuseTracer) -> None:
        self._observation = observation
        self._tracer = tracer

    def update(
        self,
        *,
        output: Any = None,
        usage: Usage | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        fields: dict[str, Any] = {}
        if output is not None:
            fields["output"] = output
        if metadata:
            fields["metadata"] = dict(metadata)
        if usage is not None:
            # The backend's shape, built here and nowhere else. No cost_details:
            # litellm holds no price for muse-spark reached through a custom
            # base, and a zero would render as a call that was free.
            fields["usage_details"] = {
                "input": usage.input_tokens,
                "output": usage.output_tokens,
            }
        if not fields or self._tracer._disabled:
            return

        try:
            self._observation.update(**fields)
        except Exception as exc:
            self._tracer._disable(exc)

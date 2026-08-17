"""The tracer port, and the no-op that is the default everywhere.

Tier 1: no network, no secrets, and no observability SDK. The point of the
port is that these tests need none of those to prove the system is safe to run
untraced, which is how it runs in CI and on any machine without the stack up.
"""

from contextlib import contextmanager

import pytest

from founder.telemetry import NullTracer, Usage, build_tracer
from founder.telemetry.langfuse import LangfuseTracer

pytestmark = pytest.mark.tier1


def test_a_null_run_yields_a_span():
    with NullTracer().run("idea run") as span:
        assert span is not None


def test_a_null_span_accepts_an_update():
    # Call sites update spans unconditionally. A null span that rejected the
    # call would make every one of them conditional on tracing being on.
    with NullTracer().run("idea run") as span:
        span.update(output={"verdict": "pivot"}, metadata={"founder": "me"})


def test_a_null_generation_accepts_usage():
    with NullTracer().generation("critique", model="m", input="hello") as generation:
        generation.update(output="hi", usage=Usage(input_tokens=10, output_tokens=5))


def test_null_observations_nest():
    # The real tracer nests through OpenTelemetry context; the null one has to
    # tolerate the same shape or the call sites cannot be written once.
    tracer = NullTracer()
    with tracer.run("idea run"):
        with tracer.step("research"):
            with tracer.generation("synthesise", model="m", input="x"):
                pass


def test_flushing_a_null_tracer_does_nothing():
    NullTracer().flush()


def test_usage_carries_both_token_counts():
    usage = Usage(input_tokens=120, output_tokens=40)

    assert (usage.input_tokens, usage.output_tokens) == (120, 40)


# -- the Langfuse adapter -----------------------------------------------------
#
# The backend client is injected, exactly as litellm is injected into
# ModelClient, so the mapping and the failure behaviour are testable at tier 1
# with no SDK installed and nothing on the network.


class FakeObservation:
    def __init__(self) -> None:
        self.updates: list[dict] = []

    def update(self, **fields) -> None:
        self.updates.append(fields)


class FakeLangfuse:
    """Records what the adapter asks the SDK to do."""

    def __init__(self) -> None:
        self.opened: list[dict] = []
        self.observations: list[FakeObservation] = []
        self.flushed = 0

    @contextmanager
    def start_as_current_observation(self, **fields):
        self.opened.append(fields)
        observation = FakeObservation()
        self.observations.append(observation)
        yield observation

    def flush(self) -> None:
        self.flushed += 1


class BrokenLangfuse:
    """The trace server, down. For a six-container stack, a normal Tuesday."""

    def start_as_current_observation(self, **fields):
        raise RuntimeError("connection refused")

    def flush(self) -> None:
        raise RuntimeError("connection refused")


def test_a_run_opens_a_span_on_the_backend():
    backend = FakeLangfuse()

    with LangfuseTracer(client=backend).run("idea run", input={"title": "x"}):
        pass

    assert backend.opened[0]["as_type"] == "span"
    assert backend.opened[0]["name"] == "idea run"
    assert backend.opened[0]["input"] == {"title": "x"}


def test_a_generation_opens_a_generation_on_the_backend():
    backend = FakeLangfuse()

    with LangfuseTracer(client=backend).generation("Answer", model="m", input="hello"):
        pass

    assert backend.opened[0]["as_type"] == "generation"
    assert backend.opened[0]["model"] == "m"


def test_usage_is_translated_into_the_backends_shape():
    # The port speaks Usage; the backend speaks usage_details. Translating here
    # is the entire reason the port is worth having.
    backend = FakeLangfuse()

    with LangfuseTracer(client=backend).generation("Answer", model="m", input="x") as generation:
        generation.update(output="hi", usage=Usage(input_tokens=120, output_tokens=40))

    assert backend.observations[0].updates[-1]["usage_details"] == {
        "input": 120,
        "output": 40,
    }


def test_cost_is_never_reported():
    # litellm holds no price for muse-spark reached through a custom base, so
    # any cost we sent would be a zero rendering as a free run.
    backend = FakeLangfuse()

    with LangfuseTracer(client=backend).generation("Answer", model="m", input="x") as generation:
        generation.update(output="hi", usage=Usage(input_tokens=1, output_tokens=2))

    assert all("cost_details" not in u for u in backend.observations[0].updates)


def test_identity_is_attached_to_the_run():
    backend = FakeLangfuse()
    propagated: list[dict] = []

    @contextmanager
    def propagate(**fields):
        propagated.append(fields)
        yield

    with LangfuseTracer(client=backend, propagate=propagate).run(
        "idea run", user_id="me", session_id="idea-1"
    ):
        pass

    assert propagated == [{"user_id": "me", "session_id": "idea-1"}]


def test_the_callers_failure_travels_out_of_an_identified_run():
    # The guard around identity is there for a propagate call that fails. The
    # caller failing inside the run is not that, and must arrive at the CLI as
    # itself: the CLI prints ResearchError and exits 1, and cannot do that for
    # an exception the tracer swapped on the way out.
    backend = FakeLangfuse()

    @contextmanager
    def propagate(**fields):
        yield

    tracer = LangfuseTracer(client=backend, propagate=propagate)

    with pytest.raises(ValueError, match="formula could not be parsed"):
        with tracer.run("research session", user_id="me", session_id="idea-1"):
            raise ValueError("formula could not be parsed")


def test_the_callers_failure_does_not_disable_telemetry(capsys):
    # Disabling on the caller's exception blames the trace stack for an error
    # that was never its fault, and silences it for the rest of the process.
    backend = FakeLangfuse()

    @contextmanager
    def propagate(**fields):
        yield

    tracer = LangfuseTracer(client=backend, propagate=propagate)

    with pytest.raises(ValueError):
        with tracer.run("research session", user_id="me"):
            raise ValueError("boom")

    assert "telemetry disabled" not in capsys.readouterr().err
    assert tracer._disabled is False


def test_a_propagate_that_raises_is_survived_like_any_other_backend_call():
    # The guard still has to do its job: identity is a nice-to-have, and a
    # propagate that throws must cost the run nothing.
    backend = FakeLangfuse()

    def propagate(**fields):
        raise RuntimeError("connection refused")

    tracer = LangfuseTracer(client=backend, propagate=propagate)

    with tracer.run("research session", user_id="me") as span:
        span.update(output="finished")


def test_a_backend_that_raises_does_not_break_the_caller():
    # The rule: observability never takes down a run. Losing a research run
    # because ClickHouse did not come up would be an absurd trade.
    tracer = LangfuseTracer(client=BrokenLangfuse())

    with tracer.run("idea run") as span:
        span.update(output="finished")

    tracer.flush()


def test_a_broken_backend_is_reported_once_and_then_left_alone(capsys):
    # A warning per model call would bury the run's actual output.
    backend = BrokenLangfuse()
    tracer = LangfuseTracer(client=backend)

    for _ in range(5):
        with tracer.step("research"):
            pass

    assert capsys.readouterr().err.count("telemetry disabled") == 1


def test_a_failure_stops_the_adapter_calling_the_backend_again():
    calls = []

    class FailsOnce(BrokenLangfuse):
        def start_as_current_observation(self, **fields):
            calls.append(fields)
            raise RuntimeError("connection refused")

    tracer = LangfuseTracer(client=FailsOnce())
    for _ in range(4):
        with tracer.step("research"):
            pass

    assert len(calls) == 1


# -- choosing a tracer at the edge --------------------------------------------


def a_settings(**overrides):
    from founder.config import load_settings

    env = {"DATABASE_URL": "postgresql://x/y"}
    env.update(overrides)
    return load_settings(env)


def test_no_langfuse_keys_gives_a_tracer_that_does_nothing():
    assert isinstance(build_tracer(a_settings()), NullTracer)


def test_one_langfuse_key_alone_is_not_enough_to_start_tracing():
    # Half a credential pair is a typo, not an intention. Starting a client
    # that will 401 on every span is a worse answer than not starting one.
    tracer = build_tracer(a_settings(LANGFUSE_PUBLIC_KEY="pk-lf-1"))

    assert isinstance(tracer, NullTracer)

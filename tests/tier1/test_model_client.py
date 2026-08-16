import json
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from founder.models import Capability, ModelError, ModelClient, Tier
from founder.models.registry import Lane

pytestmark = pytest.mark.tier1


class Answer(BaseModel):
    verdict: str = Field(min_length=1)
    score: float


def a_response(content: str, usage: SimpleNamespace | None = None) -> SimpleNamespace:
    """Mimics the shape LiteLLM returns."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=usage
    )


def tokens(prompt: int, completion: int) -> SimpleNamespace:
    return SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)


class FakeCompletion:
    """Stands in for litellm.completion. Records calls, replays scripted replies."""

    def __init__(self, *contents: str, usage: SimpleNamespace | None = None):
        self._contents = list(contents)
        self._usage = usage
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return a_response(self._contents.pop(0), usage=self._usage)


def valid_json() -> str:
    return json.dumps({"verdict": "proceed", "score": 0.7})


def client(completion: FakeCompletion) -> ModelClient:
    return ModelClient(completion=completion, api_key="k")


def test_a_valid_reply_is_returned_as_the_requested_type():
    answer = client(FakeCompletion(valid_json())).structured(
        tier=Tier.STRONG, schema=Answer, system="s", user="u"
    )

    assert isinstance(answer, Answer)
    assert answer.verdict == "proceed"


def test_the_call_uses_the_model_the_tier_resolves_to():
    # Agents name a capability band; which model fills it is the registry's
    # business. Provider ids must never appear in agent code.
    completion = FakeCompletion(valid_json())

    client(completion).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert completion.calls[0]["model"] == "openai/muse-spark-1.2-contributor"


def test_the_system_and_user_messages_are_sent_in_order():
    completion = FakeCompletion(valid_json())

    client(completion).structured(tier=Tier.MID, schema=Answer, system="be terse", user="a question")

    assert completion.calls[0]["messages"] == [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": "a question"},
    ]


def test_the_schema_is_sent_so_the_provider_constrains_the_output():
    # Repairing malformed output after the fact is far more expensive than
    # having the provider refuse to emit it.
    completion = FakeCompletion(valid_json())

    client(completion).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    response_format = completion.calls[0]["response_format"]
    assert response_format["type"] == "json_schema"
    assert "verdict" in response_format["json_schema"]["schema"]["properties"]


def test_a_capability_the_tier_cannot_satisfy_is_refused_before_any_call():
    # Failing loudly beats routing to a model that cannot do the job and
    # producing a subtly broken agent.
    completion = FakeCompletion(valid_json())

    with pytest.raises(ValueError, match="does not support"):
        client(completion).structured(
            tier=Tier.CHEAP,
            schema=Answer,
            system="s",
            user="u",
            requires={Capability.VISION},
        )

    assert completion.calls == []


def test_output_that_is_not_json_raises_a_model_error():
    with pytest.raises(ModelError, match="not valid JSON"):
        client(FakeCompletion("I think you should proceed!")).structured(
            tier=Tier.STRONG, schema=Answer, system="s", user="u"
        )


def test_json_that_violates_the_schema_is_retried_once_with_the_error():
    # Models recover from a named validation error far more often than from a
    # bare repeat, so the failure is quoted back rather than hidden.
    completion = FakeCompletion(json.dumps({"verdict": "", "score": 0.7}), valid_json())

    answer = client(completion).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert answer.verdict == "proceed"
    assert len(completion.calls) == 2
    assert "verdict" in completion.calls[1]["messages"][-1]["content"]


def test_the_call_targets_the_base_url_the_tier_declares():
    completion = FakeCompletion(valid_json())

    client(completion).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert completion.calls[0]["api_base"] == "https://api.meta.ai/v1"


def test_a_token_budget_is_set_that_leaves_room_after_reasoning():
    # These models spend most of a response on reasoning tokens before any
    # content is emitted. Too small a budget returns finish_reason "length"
    # with a null message, which looks like a broken model rather than a
    # truncated one.
    completion = FakeCompletion(valid_json())

    client(completion).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert completion.calls[0]["max_completion_tokens"] >= 4000


def test_a_reply_with_no_content_names_truncation_as_the_likely_cause():
    # The provider returns content=None when the budget ran out mid-reasoning.
    # "not valid JSON: None" would send the reader looking in the wrong place.
    # Twice, because one truncation is now retried rather than reported.
    completion = FakeCompletion(None, None)

    with pytest.raises(ModelError, match="no content"):
        client(completion).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")


def test_a_second_invalid_reply_raises_rather_than_retrying_forever():
    invalid = json.dumps({"verdict": "", "score": 0.7})
    completion = FakeCompletion(invalid, invalid)

    with pytest.raises(ModelError, match="schema"):
        client(completion).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert len(completion.calls) == 2


def test_the_api_key_is_passed_to_the_provider():
    completion = FakeCompletion(valid_json())

    client(completion).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert completion.calls[0]["api_key"] == "k"


def test_a_provider_failure_is_wrapped_rather_than_escaping_raw():
    # Without this, any provider outage or auth problem reaches the founder as
    # a litellm traceback. The adapter is the only place that knows the call
    # was a model call at all, so it is where the error gets named.
    def explode(**kwargs):
        raise RuntimeError("Missing credentials")

    with pytest.raises(ModelError, match="muse-spark-1.2-contributor"):
        ModelClient(completion=explode, api_key=None).structured(
            tier=Tier.STRONG, schema=Answer, system="s", user="u"
        )


def test_a_wrapped_provider_failure_keeps_the_original_cause():
    def explode(**kwargs):
        raise RuntimeError("Missing credentials")

    with pytest.raises(ModelError) as excinfo:
        ModelClient(completion=explode).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert isinstance(excinfo.value.__cause__, RuntimeError)


def test_a_provider_failure_is_not_retried():
    # Retrying an auth failure or a 500 just doubles the wait before the same
    # error. Only schema violations are worth a second attempt.
    calls = []

    def explode(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("boom")

    with pytest.raises(ModelError):
        ModelClient(completion=explode).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert len(calls) == 1


def test_an_empty_reply_raises_rather_than_returning_a_hollow_object():
    with pytest.raises(ModelError):
        client(FakeCompletion("")).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")


# -- a reply that ran out of budget before it finished reasoning -------------


def test_a_reply_truncated_before_it_finished_is_retried_once():
    # A live tier-5 run lost a critique this way. These models spend most of a
    # reply reasoning before emitting anything, and how long that takes varies
    # run to run, so a budget that is enough most times is not enough every
    # time. The same single retry a schema violation gets, for a failure at
    # least as likely to come out differently the second time.
    completion = FakeCompletion("", valid_json())

    answer = client(completion).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert answer.verdict == "proceed"
    assert len(completion.calls) == 2


def test_the_retry_asks_for_a_shorter_answer():
    # Repeating the request unchanged leaves the odds where they were. Saying
    # what went wrong is what made the schema retry worth having.
    completion = FakeCompletion("", valid_json())

    client(completion).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert "cut off" in completion.calls[1]["messages"][-1]["content"]


def test_a_second_truncation_is_reported_rather_than_retried_again():
    completion = FakeCompletion("", "")

    with pytest.raises(ModelError, match="truncated|cut off|no content"):
        client(completion).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert len(completion.calls) == 2


# -- what the run says about itself -------------------------------------------


def traced(completion: FakeCompletion, tracer) -> ModelClient:
    return ModelClient(completion=completion, api_key="k", tracer=tracer)


def test_a_model_call_is_recorded_as_one_generation(tracer):
    traced(FakeCompletion(valid_json()), tracer).structured(
        tier=Tier.STRONG, schema=Answer, system="s", user="u"
    )

    assert [(o.kind, o.name) for o in tracer.observations] == [("generation", "Answer")]


def test_the_generation_names_the_model_that_was_actually_called(tracer):
    # The whole point of tier routing is that the agent does not know this.
    # If a trace does not record it either, nobody knows it.
    traced(FakeCompletion(valid_json()), tracer).structured(
        tier=Tier.STRONG, schema=Answer, system="s", user="u"
    )

    assert tracer.observations[0].model == "openai/muse-spark-1.2-contributor"


def test_the_generation_records_the_tier_and_lane_it_resolved_to(tracer):
    # Section 5 forecasts 60-70% of token volume moving to the cheap tier. That
    # is only checkable if every call says which band it was.
    traced(FakeCompletion(valid_json()), tracer).structured(
        tier=Tier.STRONG, schema=Answer, system="s", user="u", lane=Lane.CONTRARIAN
    )

    metadata = tracer.observations[0].metadata
    assert metadata["tier"] == "strong"
    assert metadata["lane"] == "contrarian"


def test_the_generation_records_the_tokens_the_provider_reported(tracer):
    traced(FakeCompletion(valid_json(), usage=tokens(120, 40)), tracer).structured(
        tier=Tier.STRONG, schema=Answer, system="s", user="u"
    )

    usage = tracer.observations[0].usage
    assert (usage.input_tokens, usage.output_tokens) == (120, 40)


def test_a_reply_without_usage_is_recorded_without_inventing_counts(tracer):
    # Nothing guarantees a provider reports usage. A zero here would render as
    # a free call, which is worse than an unknown one.
    traced(FakeCompletion(valid_json()), tracer).structured(
        tier=Tier.STRONG, schema=Answer, system="s", user="u"
    )

    assert tracer.observations[0].usage is None


def test_the_generation_records_what_the_model_returned(tracer):
    traced(FakeCompletion(valid_json()), tracer).structured(
        tier=Tier.STRONG, schema=Answer, system="s", user="u"
    )

    assert tracer.observations[0].output == valid_json()


def test_a_schema_violation_records_the_retry_as_its_own_generation(tracer):
    # Today the correction round is invisible: structured() either returns or
    # raises. Two observations is what makes "how often do these models need
    # the retry" a number rather than an impression.
    completion = FakeCompletion(json.dumps({"verdict": "", "score": 0.7}), valid_json())

    traced(completion, tracer).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert tracer.names() == ["Answer", "Answer (retry: schema)"]


def test_a_truncated_reply_records_the_retry_as_its_own_generation(tracer):
    completion = FakeCompletion("", valid_json())

    traced(completion, tracer).structured(tier=Tier.STRONG, schema=Answer, system="s", user="u")

    assert tracer.names() == ["Answer", "Answer (retry: truncated)"]


def test_a_provider_failure_is_still_raised_when_traced(tracer):
    # Tracing observes failures. It must never absorb one.
    def explode(**kwargs):
        raise RuntimeError("Missing credentials")

    with pytest.raises(ModelError):
        ModelClient(completion=explode, tracer=tracer).structured(
            tier=Tier.STRONG, schema=Answer, system="s", user="u"
        )

    assert tracer.names() == ["Answer"]


def test_a_call_is_not_traced_at_all_by_default():
    # The default is off. A client built without a tracer must not reach for a
    # global one, or tiers 1-3 stop being network-free by accident.
    completion = FakeCompletion(valid_json())

    ModelClient(completion=completion).structured(
        tier=Tier.STRONG, schema=Answer, system="s", user="u"
    )

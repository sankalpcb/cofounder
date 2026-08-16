"""The single place a model is called.

Every model call in the system goes through here, which is what makes the
provider-agnosticism requirement enforceable rather than aspirational: no
provider SDK is imported outside this package, and agents name a capability
tier rather than a model.

The client only returns typed objects. Free text is never a valid return value
for a specialist, so a client that could hand one back would be an open door.
"""

import json
from collections.abc import Callable
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from founder.models.registry import Capability, Lane, ModelSpec, Tier, resolve
from founder.telemetry import NullTracer, Tracer, Usage

T = TypeVar("T", bound=BaseModel)


#: Generous by necessity: these models spend most of a reply on reasoning
#: tokens before emitting any content, so a budget sized for the answer alone
#: returns finish_reason "length" and a null message.
MAX_COMPLETION_TOKENS = 32000


def _usage(response: Any) -> Usage | None:
    """Token counts, or nothing.

    Nothing guarantees a provider reports usage, and a zero would render in a
    trace as a call that cost nothing rather than a call whose cost is unknown.
    """
    reported = getattr(response, "usage", None)
    if reported is None:
        return None
    return Usage(
        input_tokens=getattr(reported, "prompt_tokens", 0) or 0,
        output_tokens=getattr(reported, "completion_tokens", 0) or 0,
    )


class ModelError(Exception):
    """Raised when a model's reply cannot be turned into the requested type."""


class TruncatedReply(ModelError):
    """Raised when a reply ran out of budget before it produced any content.

    A subclass rather than a flag because it is the one model failure worth
    retrying on its own terms. A 401 will still be a 401; a reply that spent
    its whole budget reasoning may not, because how long that takes varies
    from run to run. A live tier-5 run lost an entire critique to this.
    """


def _default_completion(**kwargs: Any) -> Any:
    import litellm

    return litellm.completion(**kwargs)


class ModelClient:
    def __init__(
        self,
        completion: Callable[..., Any] = _default_completion,
        api_key: str | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        # The completion function is injected so tests exercise the real
        # parsing, validation and retry logic without a network call.
        self._completion = completion
        self._api_key = api_key
        # Off unless someone hands one in. A client that reached for a global
        # tracer would quietly give tiers 1-3 a network dependency.
        self._tracer = tracer or NullTracer()

    def structured(
        self,
        *,
        tier: Tier,
        schema: type[T],
        system: str,
        user: str,
        requires: set[Capability] | None = None,
        lane: Lane = Lane.DEFAULT,
    ) -> T:
        """Call the model filling ``tier`` and return a validated ``schema``.

        One retry on a schema violation, with the validation error quoted back:
        models correct a named error far more often than a bare repeat, and a
        second failure is a prompt problem that retrying will not fix.

        ``lane`` is how an agent asks not to share a model with the
        orchestrator. See ``Lane``.
        """
        spec = resolve(tier, requires, lane=lane)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        # Named for the schema because that is what this layer knows. It does
        # not know which agent called it, and asking every agent to say so
        # would put a tracer in twelve signatures to earn a nicer label.
        observed = schema.__name__
        about = {
            "tier": tier.value,
            "lane": lane.value,
            "provider": spec.provider,
            "schema": observed,
        }

        try:
            return self._attempt(spec, schema, messages, name=observed, about=about)
        except ValidationError as first_failure:
            retry = "schema"
            messages = messages + [
                {
                    "role": "user",
                    "content": (
                        "Your previous reply did not satisfy the schema:\n"
                        f"{first_failure}\n"
                        "Return corrected JSON only."
                    ),
                }
            ]
        except TruncatedReply:
            retry = "truncated"
            # Not a prompt problem, so nothing is quoted back — but repeating
            # the request unchanged leaves the odds exactly where they were.
            # Asking for less reasoning is the only lever available here.
            messages = messages + [
                {
                    "role": "user",
                    "content": (
                        "Your previous reply was cut off before you produced any "
                        "answer, because you spent the whole budget thinking. "
                        "Reason briefly and answer directly. Return JSON only."
                    ),
                }
            ]

        try:
            return self._attempt(
                spec,
                schema,
                messages,
                name=f"{observed} (retry: {retry})",
                about={**about, "retry": retry},
            )
        except ValidationError as second_failure:
            raise ModelError(
                f"{spec.model_id} did not satisfy the schema after a retry: {second_failure}"
            ) from second_failure

    def _attempt(
        self,
        spec: ModelSpec,
        schema: type[T],
        messages: list[dict],
        *,
        name: str,
        about: dict[str, Any],
    ) -> T:
        with self._tracer.generation(
            name, model=spec.model_id, input=messages, metadata=about
        ) as generation:
            return self._call(spec, schema, messages, generation)

    def _call(self, spec: ModelSpec, schema: type[T], messages: list[dict], generation) -> T:
        try:
            response = self._completion(
                model=spec.model_id,
                messages=messages,
                api_key=self._api_key,
                api_base=spec.api_base,
                max_completion_tokens=MAX_COMPLETION_TOKENS,
                response_format={
                    "type": "json_schema",
                    "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
                },
            )
        except Exception as exc:
            # This adapter is the only layer that knows a model was called at
            # all, so it is where a provider outage or auth failure gets named
            # instead of surfacing as a provider SDK traceback. Not retried:
            # a second attempt at a 401 just doubles the wait.
            raise ModelError(f"calling {spec.model_id} failed: {exc}") from exc

        # Recorded before the content is looked at, because a reply that spent
        # its whole budget reasoning still spent it. Those are the calls whose
        # cost is most worth seeing, and dropping their usage would make the
        # expensive failure the one that looks free.
        generation.update(usage=_usage(response))

        content = response.choices[0].message.content
        generation.update(output=content)
        if not content:
            # An exhausted budget returns a null message, because reasoning
            # tokens are spent before any content. Reporting that as "not
            # valid JSON" would send the reader hunting for a prompt problem.
            raise TruncatedReply(
                f"{spec.model_id} returned no content — the reply was most likely "
                f"truncated before it finished reasoning"
            )

        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ModelError(
                f"{spec.model_id} returned content that is not valid JSON: {content!r}"
            ) from exc
        return schema.model_validate(payload)

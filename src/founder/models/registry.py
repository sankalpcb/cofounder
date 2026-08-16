"""Tier -> model resolution.

Tiers are capability bands, not specific models. An agent asks for a tier and
declares the capabilities it needs; the registry returns a model that satisfies
them, or refuses. This is what keeps agent code free of provider details —
changing which model fills a band is a change to ``_REGISTRY`` and nothing else.
"""

from dataclasses import dataclass
from enum import Enum

#: Meta's Model API. The older Llama API at api.llama.com was retired in July
#: 2026 and now returns a sunset response, so nothing should point there.
META_API_BASE = "https://api.meta.ai/v1"

#: The API is OpenAI-compatible — same chat/completions shape, same
#: response_format, bearer auth — so it is reached through LiteLLM's openai
#: adapter aimed at a custom base rather than a provider-specific integration.
_LITELLM_ADAPTER = "openai"


class Tier(Enum):
    """Capability bands agents route by."""

    STRONG = "strong"
    MID = "mid"
    CHEAP = "cheap"


class Lane(Enum):
    """Which pool a model is drawn from within a tier.

    Spec section 4.6 requires the Critic run on a *different provider* than
    the orchestrator, so that correlated blind spots do not compound: a model
    asked to check another model's optimism is a poor check when both were
    trained to be optimistic about the same things.

    Provider diversity is a property of the registry, not of the Critic, so
    the Critic asks for a lane and never names a vendor. Today both lanes are
    served by Meta — it is the only provider configured — so the contrarian
    lane buys a different *model*, which is the weaker half of the defence and
    is documented as such rather than presented as satisfied. Pointing
    ``_CONTRARIAN`` at a second provider is the whole change when one exists;
    no agent code moves.
    """

    DEFAULT = "default"
    CONTRARIAN = "contrarian"


class Capability(Enum):
    """Features an agent may require of whichever model fills its tier."""

    TOOL_USE = "tool_use"
    STRUCTURED_OUTPUT = "structured_output"
    LONG_CONTEXT = "long_context"
    EXTENDED_REASONING = "extended_reasoning"
    VISION = "vision"


@dataclass(frozen=True)
class ModelSpec:
    #: Provider-qualified id, e.g. "openai/muse-spark-1.2". What LiteLLM is called with.
    model_id: str
    #: Who actually serves it, which is not the same as the adapter used to reach it.
    provider: str
    api_base: str
    capabilities: frozenset[Capability]


#: Every muse-spark model reasons before answering and honours a json_schema
#: response format; none of them accept images.
_TEXT_CAPABILITIES = frozenset(
    {
        Capability.TOOL_USE,
        Capability.STRUCTURED_OUTPUT,
        Capability.LONG_CONTEXT,
        Capability.EXTENDED_REASONING,
    }
)


def _meta(model: str) -> ModelSpec:
    return ModelSpec(
        model_id=f"{_LITELLM_ADAPTER}/{model}",
        provider="meta",
        api_base=META_API_BASE,
        capabilities=_TEXT_CAPABILITIES,
    )


#: Three models exist on this API, but only one is sanctioned for ordinary
#: work, so every band maps onto it. The tiers stay as a routing vocabulary —
#: agents keep declaring what they need and the cost model keeps reading the
#: band — but a tier no longer buys a cheaper model. Giving a band its own
#: model again is a change here and nowhere else.
_REGISTRY: dict[Tier, ModelSpec] = {
    Tier.STRONG: _meta("muse-spark-1.2-contributor"),
    Tier.MID: _meta("muse-spark-1.2-contributor"),
    Tier.CHEAP: _meta("muse-spark-1.2-contributor"),
}


#: The contrarian pool, and the one sanctioned exception to the single-model
#: rule above: a Critic running the same model it is checking shares that
#: model's blind spots exactly, which is the failure spec 4.6 exists to
#: prevent. Only the strong tier has an entry, because only the Critic asks
#: for the lane; every other tier falls back to the default rather than
#: failing, so asking for diversity is never an error.
_CONTRARIAN: dict[Tier, ModelSpec] = {
    Tier.STRONG: _meta("muse-spark-1.2"),
}


def resolve(
    tier: Tier, requires: set[Capability] | None = None, *, lane: Lane = Lane.DEFAULT
) -> ModelSpec:
    """Return the model filling ``tier``, or raise if it lacks a required capability.

    Refusing is deliberate: silently routing to a model that cannot do what the
    agent needs produces a subtly broken agent rather than a loud failure.
    """
    spec = (
        _CONTRARIAN.get(tier, _REGISTRY[tier]) if lane is Lane.CONTRARIAN else _REGISTRY[tier]
    )
    missing = set(requires or ()) - spec.capabilities
    if missing:
        names = ", ".join(sorted(c.value for c in missing))
        raise ValueError(f"{spec.model_id} (tier {tier.value}) does not support: {names}")
    return spec

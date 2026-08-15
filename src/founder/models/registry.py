"""Tier -> model resolution.

Tiers are capability bands, not specific models. An agent asks for a tier and
declares the capabilities it needs; the registry returns a model that satisfies
them, or refuses. This is what keeps agent code free of provider details.
"""

from dataclasses import dataclass
from enum import Enum

#: Placeholder standing in for every tier during early implementation.
#: Replacing this, or fanning the tiers out to distinct models, is a change to
#: ``_REGISTRY`` below and touches no agent code. See spec section 5.
PLACEHOLDER_MODEL = "muse-spark-contributor"

#: Meta serves the placeholder. LiteLLM routes on "<provider>/<model>", so this
#: prefix is what makes the id resolvable rather than a bare name.
PLACEHOLDER_PROVIDER = "meta_llama"


class Tier(Enum):
    """Capability bands agents route by."""

    STRONG = "strong"
    MID = "mid"
    CHEAP = "cheap"


class Capability(Enum):
    """Features an agent may require of whichever model fills its tier."""

    TOOL_USE = "tool_use"
    STRUCTURED_OUTPUT = "structured_output"
    LONG_CONTEXT = "long_context"
    EXTENDED_REASONING = "extended_reasoning"
    VISION = "vision"


@dataclass(frozen=True)
class ModelSpec:
    #: Provider-qualified id, e.g. "meta_llama/muse-spark-contributor".
    #: This is what LiteLLM is called with.
    model_id: str
    provider: str
    capabilities: frozenset[Capability]


_PLACEHOLDER_CAPABILITIES = frozenset(
    {
        Capability.TOOL_USE,
        Capability.STRUCTURED_OUTPUT,
        Capability.LONG_CONTEXT,
        Capability.EXTENDED_REASONING,
    }
)

_REGISTRY: dict[Tier, ModelSpec] = {
    tier: ModelSpec(
        model_id=f"{PLACEHOLDER_PROVIDER}/{PLACEHOLDER_MODEL}",
        provider=PLACEHOLDER_PROVIDER,
        capabilities=_PLACEHOLDER_CAPABILITIES,
    )
    for tier in Tier
}


def resolve(tier: Tier, requires: set[Capability] | None = None) -> ModelSpec:
    """Return the model filling ``tier``, or raise if it lacks a required capability.

    Refusing is deliberate: silently routing to a model that cannot do what the
    agent needs produces a subtly broken agent rather than a loud failure.
    """
    spec = _REGISTRY[tier]
    missing = set(requires or ()) - spec.capabilities
    if missing:
        names = ", ".join(sorted(c.value for c in missing))
        raise ValueError(f"{spec.model_id} (tier {tier.value}) does not support: {names}")
    return spec

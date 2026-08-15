import pytest

from founder.models import Capability, Tier, resolve

pytestmark = pytest.mark.tier1


def test_resolving_a_tier_returns_a_provider_qualified_model_id():
    # LiteLLM routes on "<provider>/<model>", so the qualified form is what
    # callers must receive — a bare model name would resolve to no provider.
    assert resolve(Tier.STRONG).model_id == "meta_llama/muse-spark-contributor"


def test_the_provider_is_reported_separately_from_the_model_id():
    assert resolve(Tier.STRONG).provider == "meta_llama"


def test_every_tier_currently_resolves_to_the_same_placeholder():
    # Placeholder phase: tier plumbing is exercised but has no behavioural
    # effect until distinct models are chosen. See spec section 5.
    resolved = {tier: resolve(tier).model_id for tier in Tier}

    assert set(resolved.values()) == {"meta_llama/muse-spark-contributor"}


def test_resolve_rejects_a_capability_the_model_does_not_declare():
    with pytest.raises(ValueError, match="does not support"):
        resolve(Tier.CHEAP, requires={Capability.VISION})


def test_resolve_returns_the_model_when_required_capabilities_are_declared():
    spec = resolve(Tier.STRONG, requires={Capability.TOOL_USE, Capability.STRUCTURED_OUTPUT})

    assert spec.model_id == "meta_llama/muse-spark-contributor"

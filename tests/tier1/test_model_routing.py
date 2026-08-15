import pytest

from founder.models import Capability, Tier, resolve

pytestmark = pytest.mark.tier1

API_BASE = "https://api.meta.ai/v1"


def test_each_tier_resolves_to_a_distinct_model():
    # The placeholder phase is over: tiers now have a behavioural effect, so
    # asking for cheap and asking for strong must not land on the same model.
    resolved = {tier: resolve(tier).model_id for tier in Tier}

    assert len(set(resolved.values())) == len(Tier)


def test_the_strong_tier_gets_the_contributor_model():
    assert resolve(Tier.STRONG).model_id.endswith("muse-spark-1.2-contributor")


def test_the_cheap_tier_gets_the_older_generation():
    assert resolve(Tier.CHEAP).model_id.endswith("muse-spark-1.1")


def test_model_ids_carry_the_litellm_provider_prefix():
    # LiteLLM routes on "<provider>/<model>". The Meta Model API is
    # OpenAI-compatible, so it is reached through the openai adapter pointed
    # at a custom base rather than a bespoke provider integration.
    assert resolve(Tier.MID).model_id == "openai/muse-spark-1.2"


def test_every_tier_reports_the_meta_model_api_base():
    # api.llama.com was retired in July 2026 and its replacement lives on a
    # different host, so the base url travels with the spec rather than being
    # remembered at each call site.
    assert {resolve(tier).api_base for tier in Tier} == {API_BASE}


def test_the_provider_is_reported_separately_from_the_model_id():
    assert resolve(Tier.STRONG).provider == "meta"


def test_resolve_rejects_a_capability_the_model_does_not_declare():
    with pytest.raises(ValueError, match="does not support"):
        resolve(Tier.CHEAP, requires={Capability.VISION})


def test_resolve_returns_the_model_when_required_capabilities_are_declared():
    spec = resolve(Tier.STRONG, requires={Capability.TOOL_USE, Capability.STRUCTURED_OUTPUT})

    assert spec.model_id.endswith("muse-spark-1.2-contributor")


def test_every_tier_supports_structured_output():
    # Free text is never a valid return value for a specialist, so a model
    # that cannot be constrained to a schema cannot fill any tier.
    for tier in Tier:
        assert Capability.STRUCTURED_OUTPUT in resolve(tier).capabilities

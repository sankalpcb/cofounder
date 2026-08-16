import pytest

from founder.models import Capability, Lane, Tier, resolve

pytestmark = pytest.mark.tier1

API_BASE = "https://api.meta.ai/v1"


def test_every_tier_resolves_to_the_contributor_model():
    # The default lane is deliberately collapsed onto one model: the tiers
    # still exist as a routing vocabulary, but none of them may spend a call
    # on 1.2 or 1.1. Only the contrarian lane is exempt.
    resolved = {resolve(tier).model_id for tier in Tier}

    assert resolved == {"openai/muse-spark-1.2-contributor"}


def test_the_strong_tier_gets_the_contributor_model():
    assert resolve(Tier.STRONG).model_id.endswith("muse-spark-1.2-contributor")


def test_the_cheap_tier_does_not_fall_back_to_an_older_generation():
    # Cheap is a budget signal, not a licence to route elsewhere.
    assert resolve(Tier.CHEAP).model_id.endswith("muse-spark-1.2-contributor")


def test_model_ids_carry_the_litellm_provider_prefix():
    # LiteLLM routes on "<provider>/<model>". The Meta Model API is
    # OpenAI-compatible, so it is reached through the openai adapter pointed
    # at a custom base rather than a bespoke provider integration.
    assert resolve(Tier.MID).model_id == "openai/muse-spark-1.2-contributor"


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


# -- lanes: the Critic must not share blind spots with the orchestrator -----


def test_the_contrarian_lane_resolves_to_a_different_model_than_the_default():
    # Spec 4.6, defence 2. Today both lanes are served by Meta, so this is the
    # weaker half of that defence — but a Critic on the same *model* as the
    # orchestrator shares its blind spots exactly, and this is what stops that
    # happening by accident.
    assert resolve(Tier.STRONG, lane=Lane.CONTRARIAN).model_id != resolve(Tier.STRONG).model_id


def test_the_default_lane_is_what_an_unlaned_call_gets():
    assert resolve(Tier.STRONG, lane=Lane.DEFAULT) == resolve(Tier.STRONG)


def test_the_contrarian_lane_still_honours_capability_requirements():
    with pytest.raises(ValueError, match="does not support"):
        resolve(Tier.STRONG, requires={Capability.VISION}, lane=Lane.CONTRARIAN)


def test_a_tier_with_no_contrarian_model_falls_back_rather_than_failing():
    # Only the strong tier has a contrarian entry, because only the Critic
    # needs one. A cheap-tier call asking for the lane should still get a
    # model rather than a KeyError.
    assert resolve(Tier.CHEAP, lane=Lane.CONTRARIAN).model_id == resolve(Tier.CHEAP).model_id


def test_the_contrarian_lane_records_which_provider_serves_it():
    # The unmet half of the defence is measurable rather than assumed: when a
    # second provider is configured this stops matching, and that is the
    # signal that 4.6 is finally satisfied in full.
    assert resolve(Tier.STRONG, lane=Lane.CONTRARIAN).provider == "meta"

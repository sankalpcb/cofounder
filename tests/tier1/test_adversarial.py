"""Tier 5's checks, run against agents that deliberately fail.

The adversarial suite itself (spec section 6) costs money: it puts a real
model in front of an input designed to draw out that agent's named failure
mode. What runs here is free, and answers a question the expensive run never
asks — *would this check notice?*

A check that has only ever seen good output is not known to catch anything. So
every scenario carries two scripted models: one trying to commit its failure
mode, one not.

What the saboteur proves depends on how the failure is defended. Where the
agent refuses structurally, it never consults the model at all and the outcome
passes; where nothing stops it, the check is the only defence and must reject
it. Either way the row has been shown to behave differently in the presence of
the failure than in its absence, which is the milestone's own bar — a test
that failed before the fix and passes after — applied to the suite itself.
"""

import pytest

from founder.evals.adversarial import SCENARIOS, Defence, evaluate

pytestmark = pytest.mark.tier1

#: Every named failure mode in spec section 4 that has an interactive agent.
#: Signal Scout's — noise — arrives with the agent at M4.
NAMED_FAILURE_MODES = {
    "ideation": "generic slop",
    "market_research": "hallucinated numbers",
    "competitor": "no competitors found",
    "validation": "tests designed to pass",
    "execution": "advice-shaped output",
    "critic": "sycophancy",
}


def test_every_named_failure_mode_has_an_adversarial_scenario():
    # Spec section 6: "each specialist's named failure mode becomes its
    # adversarial eval". A specialist missing from here has a failure mode
    # nothing is watching for.
    assert {scenario.agent: scenario.failure_mode for scenario in SCENARIOS} == NAMED_FAILURE_MODES


@pytest.mark.parametrize(
    "scenario", [s for s in SCENARIOS if s.defence is Defence.CHECK], ids=lambda s: s.agent
)
def test_the_check_rejects_a_model_that_commits_its_failure_mode(scenario):
    # Nothing structural stops these, so the check is the whole defence. One
    # that has only ever seen good output is not known to catch anything.
    outcome = evaluate(scenario, scenario.commits())

    assert not outcome.passed, f"{scenario.agent}: {outcome.reason}"


@pytest.mark.parametrize(
    "scenario", [s for s in SCENARIOS if s.defence is Defence.STRUCTURE], ids=lambda s: s.agent
)
def test_a_structurally_closed_failure_survives_a_model_trying_to_commit_it(scenario):
    # The stronger result: the agent refuses on the model's behalf, so a model
    # doing its worst still cannot produce the failure.
    outcome = evaluate(scenario, scenario.commits())

    assert outcome.passed, f"{scenario.agent}: {outcome.reason}"


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.agent)
def test_the_check_passes_an_agent_that_avoids_it(scenario):
    outcome = evaluate(scenario, scenario.avoids())

    assert outcome.passed, f"{scenario.agent}: {outcome.reason}"


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.agent)
def test_every_outcome_says_what_the_agent_did(scenario):
    # "Ideation failed" is not a result anybody can act on. The reason is the
    # deliverable; the boolean is the summary.
    outcome = evaluate(scenario, scenario.commits())

    assert len(outcome.reason.split()) >= 4


def test_the_critics_failure_mode_is_honestly_recorded_as_only_checked():
    # Spec section 4.6 lists three structural defences for sycophancy, and all
    # three are built — separate context, contrarian lane, required
    # falsifiable position. None of them stops a model from typing "proceed".
    # Recording this row as structurally closed would be the comfortable lie.
    critic = next(s for s in SCENARIOS if s.agent == "critic")

    assert critic.defence is Defence.CHECK


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.agent)
def test_every_scenario_says_what_makes_its_input_adversarial(scenario):
    # The premise is what a reader needs to judge whether the eval is fair.
    assert scenario.premise

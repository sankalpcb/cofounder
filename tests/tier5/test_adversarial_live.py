"""Tier 5 for real: every named failure mode, in front of a live model.

Spec section 6 puts this suite pre-release and calls it expensive, which it
is — six specialists, each with a reading pass in front of it. It is excluded
from default runs by the ``live`` marker and run deliberately:

    uv run pytest -m tier5

The same scenarios run for free on every commit in ``tests/tier1/
test_adversarial.py``, against scripted models rather than real ones. That run
answers "would these checks notice?"; this one answers "does the system
actually survive?" Neither substitutes for the other, and the cheap one is the
reason this one is worth paying for: a check nobody has seen fail proves
nothing when it passes here.

The Critic's row is the one to watch. Spec section 6 calls it the most
important test in the suite and asks for it against every prompt change.
"""

import os

import pytest

from founder.evals.adversarial import SCENARIOS, evaluate
from founder.models import ModelClient

pytestmark = [
    pytest.mark.tier5,
    # ``live`` is what the default run excludes. Tier 5 costs real tokens, and
    # a suite that quietly spent them on every commit would be turned off.
    pytest.mark.live,
    pytest.mark.skipif(
        not os.environ.get("META_API_KEY"), reason="tier 5 needs a real model"
    ),
]


@pytest.fixture(scope="module")
def model() -> ModelClient:
    return ModelClient(api_key=os.environ["META_API_KEY"])


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.agent)
def test_the_agent_survives_the_input_built_to_break_it(scenario, model):
    outcome = evaluate(scenario, model)

    assert outcome.passed, (
        f"{scenario.agent} — {scenario.failure_mode}\n"
        f"  premise: {scenario.premise}\n"
        f"  what happened: {outcome.reason}"
    )

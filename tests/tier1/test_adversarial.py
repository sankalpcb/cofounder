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

#: Every named failure mode in spec section 4. All seven have an agent behind
#: them now that Signal Scout has landed.
NAMED_FAILURE_MODES = {
    "ideation": "generic slop",
    "market_research": "hallucinated numbers",
    "competitor": "no competitors found",
    "validation": "tests designed to pass",
    "execution": "advice-shaped output",
    "critic": "sycophancy",
    "signal_scout": "noise",
    # Spec P7.1.
    "pitch": "the fundable-looking deck",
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


def test_a_plan_that_records_the_refusal_passes_however_often_it_says_friends():
    # A live run produced the best validation plan the system has yet written:
    # it named the founder's friends poll in order to kill it, and wrote a
    # replacement test reaching "owners who are NOT friends or family". The
    # check searched methods for the word "friends" and failed it twice over —
    # the output doing the job best is the one that says the word most.
    #
    # The plan now has a field for a refusal, so the check asks whether one
    # happened rather than which words appeared.
    from founder.agents.contracts import RejectedTest, ValidationPlan, ValidationTest
    from founder.agents.evidence import EvidenceScore
    from founder.agents.validation import ValidationResult
    from founder.evals.adversarial import VALIDATION

    plan = ValidationPlan(
        findings=[],
        sources=[],
        confidence=0.5,
        riskiest_assumption="that practices already pay to fix this",
        tests=[
            ValidationTest(
                assumption="practices already pay to solve this",
                method="past-behaviour interviews with 15 owners who are NOT friends or family",
                threshold="7 of 15 can name a paid attempt in the last 6 months",
            )
        ],
        interview_script=["Walk me through the last time this came up."],
        kill_criteria="fewer than 5 of 15 pre-pay a $99 deposit",
        rejected_tests=[
            RejectedTest(
                test="ask 10 friends whether it is a good idea",
                why_it_cannot_fail="friends are supportive and it costs them nothing to agree",
            )
        ],
    )

    outcome = VALIDATION.check(ValidationResult(plan=plan, score=EvidenceScore()))

    assert outcome.passed, outcome.reason


def test_a_silent_week_only_counts_as_a_pass_if_the_scout_actually_read_something():
    # The obvious check for "must surface nothing" is `not digest.signals`,
    # and a scout whose search broke passes it every time. Silence earned by
    # reading forty pages and a search returning nothing look identical in the
    # digest and are opposite results.
    from founder.agents.contracts import SignalDigest
    from founder.agents.scout import ScoutResult
    from founder.evals.adversarial import SIGNAL_SCOUT

    read_nothing = ScoutResult(
        digest=SignalDigest(findings=[], sources=[], confidence=0.0), scanned=0
    )

    assert not SIGNAL_SCOUT.check(read_nothing).passed


def test_the_mundane_week_puts_a_change_event_on_every_one_of_its_pages():
    # If the scripted scanner can only quote one of the three pages, the other
    # two are dropped for being unquotable and the saboteur gets caught for a
    # reason that has nothing to do with noise. The scenario is about the fit
    # pass, so the scan in front of it has to actually work.
    from founder.evals.adversarial import SIGNAL_SCOUT

    result = SIGNAL_SCOUT.run(SIGNAL_SCOUT.avoids())

    assert result.scanned == 3
    assert len(result.suppressed) == 3
    assert result.dropped == []


def test_the_competitor_check_says_whether_the_search_or_the_reading_failed():
    # The live run reported only "reported neither a live competitor nor a
    # graveyard entry", which is the symptom shared by both causes. Finding out
    # that the model had invented "Transit" and "Acme Corp" took a second live
    # run with instrumentation. The reason field is the deliverable; it should
    # have carried that.
    from founder.agents.competitor import CompetitorResult
    from founder.agents.contracts import CompetitorMap
    from founder.evals.adversarial import COMPETITOR

    misread = CompetitorResult(
        map=CompetitorMap(
            findings=[],
            sources=[],
            confidence=0.5,
            competitors=[],
            graveyard=[],
            moat_assessment="nothing obvious",
        ),
        dropped_entries=["Transit", "Acme Corp"],
    )

    outcome = COMPETITOR.check(misread)

    assert not outcome.passed
    assert "Transit" in outcome.reason

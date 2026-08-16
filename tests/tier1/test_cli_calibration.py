"""Filing hand labels, measuring the judge against them, and reporting the gap.

Spec section 6 gates every tier-4 number on ~20 hand labels per rubric. These
are the commands that make those labels possible to produce: the corpus fills
from ordinary runs, a person labels it without a model or a key, and one
command measures the judge against what they said.
"""

import uuid
from datetime import datetime, timezone

import pytest
from typer.testing import CliRunner

from founder.agents.contracts import (
    Citation,
    Critique,
    FoundersEdge,
    IdeaProposal,
    IdeaProposals,
    Source,
    Verdict,
)
from founder.agents.critic import CritiqueResult
from founder.agents.evidence import EvidenceScore
from founder.agents.ideation import IdeationResult
from founder.config import Settings
from founder.evals.calibration import MINIMUM_HAND_LABELS
from founder.evals.labels import LabelBook
from founder.evals.rubrics import CRITIQUE_SUBSTANCE, IDEA_NON_GENERICITY, judge_fingerprint
from founder.memory.store import InMemoryStore
from founder.models import Lane
from founder.orchestrator import cli

pytestmark = pytest.mark.tier1

runner = CliRunner()

IDEA_RUBRIC = IDEA_NON_GENERICITY.name
CRITIQUE_RUBRIC = CRITIQUE_SUBSTANCE.name


def a_source() -> Source:
    return Source(
        id=uuid.uuid4(), url="https://example.com/a", fetched_at=datetime.now(timezone.utc)
    )


@pytest.fixture
def wire(monkeypatch):
    """Replace the real wiring so the CLI runs with no network or database."""

    def _wire(store: InMemoryStore | None = None) -> InMemoryStore:
        store = store or InMemoryStore()
        monkeypatch.setattr(cli, "build_store", lambda settings: store)
        monkeypatch.setattr(cli, "build_model", lambda settings, tracer=None: object())
        monkeypatch.setattr(cli, "build_search", lambda settings, tracer=None: object())
        monkeypatch.setattr(
            cli, "build_parts", lambda settings, tracer=None: (store, object(), object())
        )
        monkeypatch.setattr(
            cli,
            "load_settings",
            lambda env: Settings(
                database_url="postgresql:///x", tavily_api_key="k", meta_api_key="m"
            ),
        )
        return store

    return _wire


def stub(monkeypatch, name: str, result):
    class Stub:
        def __init__(self, **kwargs):
            pass

        def __getattr__(self, _):
            return lambda **kwargs: result

    monkeypatch.setattr(cli, name, Stub)


def a_proposal(title: str, source: Source) -> IdeaProposal:
    return IdeaProposal(
        title=title,
        one_liner="automated recall scheduling",
        pain_evidence=Citation(source_id=source.id, quote="no-shows cost thousands"),
        why_this_founder=FoundersEdge(
            fact_id=uuid.uuid4(),
            fact_value="shipped payments for 200 dental clinics",
            why="you already sell into these practices",
        ),
        why_now="practices are cutting front-desk headcount",
        first_customer="the practice managers from the payments rollout",
    )


def two_proposals() -> IdeationResult:
    source = a_source()
    return IdeationResult(
        report=IdeaProposals(
            findings=[],
            sources=[source],
            confidence=0.6,
            proposals=[
                a_proposal("Recall autopilot", source),
                a_proposal("Chair-gap filler", source),
            ],
        )
    )


def a_critique() -> CritiqueResult:
    return CritiqueResult(
        critique=Critique(
            findings=[],
            sources=[],
            confidence=0.7,
            fatal_flaws=["practices will not switch booking systems mid-year"],
            graveyard_analysis="two seat-priced competitors shut in 2024",
            verdict=Verdict.KILL,
            what_would_change_my_mind="three practices paying a deposit up front",
        ),
        score=EvidenceScore(),
    )


# -- collecting, as a side effect of ordinary use -------------------------


def test_ideating_collects_one_entry_per_proposal(wire, monkeypatch, tmp_path):
    # One per proposal, not one per run: the rubric asks whether *this*
    # proposal is specific, and a label covering two is not comparable
    # against a judge that graded each on its own.
    wire()
    stub(monkeypatch, "Ideation", two_proposals())

    runner.invoke(cli.app, ["ideate", "--labels", str(tmp_path)])

    assert len(LabelBook.load(IDEA_RUBRIC, tmp_path).unlabelled) == 2


def test_a_collected_proposal_carries_the_command_that_produced_it(wire, monkeypatch, tmp_path):
    wire()
    stub(monkeypatch, "Ideation", two_proposals())

    runner.invoke(cli.app, ["ideate", "--labels", str(tmp_path)])

    assert LabelBook.load(IDEA_RUBRIC, tmp_path).entries[0].produced_by == "founder ideate"


def test_critiquing_collects_the_whole_critique_as_one_entry(wire, monkeypatch, tmp_path):
    store = wire()
    founder_id = store.ensure_founder("me")
    store.save_idea(founder_id=founder_id, title="ClinicBook", one_liner="booking software")
    stub(monkeypatch, "Critic", a_critique())

    runner.invoke(cli.app, ["critique", "ClinicBook", "--labels", str(tmp_path)])

    assert len(LabelBook.load(CRITIQUE_RUBRIC, tmp_path).unlabelled) == 1


def test_a_corpus_that_cannot_be_written_does_not_take_the_run_down_with_it(
    wire, monkeypatch, tmp_path
):
    # A labelling chore must never cost a founder the run they asked for.
    wire()
    stub(monkeypatch, "Ideation", two_proposals())
    monkeypatch.setattr(
        cli.LabelBook, "save", lambda *a, **k: (_ for _ in ()).throw(OSError("read-only"))
    )

    result = runner.invoke(cli.app, ["ideate", "--labels", str(tmp_path)])

    assert result.exit_code == 0
    assert "Recall autopilot" in result.output
    assert "not collected for tier-4 labelling" in result.output


# -- labelling ------------------------------------------------------------


def a_corpus(tmp_path, outputs: int = 3, rubric: str = IDEA_RUBRIC) -> LabelBook:
    book = LabelBook(rubric=rubric)
    for index in range(outputs):
        book = book.collect(f"proposal {index}", produced_by="founder ideate")
    book.save(tmp_path)
    return book


def test_labelling_files_each_answer_and_reports_the_distance_to_the_gate(tmp_path):
    a_corpus(tmp_path, outputs=2)

    result = runner.invoke(
        cli.app, ["label", IDEA_RUBRIC, "--labels", str(tmp_path)], input="specific\ngeneric\n"
    )

    assert LabelBook.load(IDEA_RUBRIC, tmp_path).samples == [
        ("proposal 0", "specific"),
        ("proposal 1", "generic"),
    ]
    assert f"2 of {MINIMUM_HAND_LABELS}" in result.output


def test_stopping_halfway_keeps_every_label_already_filed(tmp_path):
    # Ctrl-D at the third output. The same bargain onboarding strikes with a
    # half-finished interview: a sitting that must be completed or wasted is a
    # sitting nobody starts.
    a_corpus(tmp_path, outputs=3)

    runner.invoke(
        cli.app, ["label", IDEA_RUBRIC, "--labels", str(tmp_path)], input="specific\nnarrowed\n"
    )

    assert len(LabelBook.load(IDEA_RUBRIC, tmp_path).labelled) == 2


def test_the_scale_and_what_each_label_means_are_shown_before_anything_is_asked(tmp_path):
    # A grader choosing between bare words is guessing at the same scale the
    # judge was given a glossary for.
    a_corpus(tmp_path, outputs=1)

    result = runner.invoke(
        cli.app, ["label", IDEA_RUBRIC, "--labels", str(tmp_path)], input="specific\n"
    )

    for label in IDEA_NON_GENERICITY.labels:
        assert label.meaning in result.output


def test_an_answer_off_the_scale_is_skipped_rather_than_stored(tmp_path):
    a_corpus(tmp_path, outputs=2)

    result = runner.invoke(
        cli.app, ["label", IDEA_RUBRIC, "--labels", str(tmp_path)], input="meh\ngeneric\n"
    )

    assert "skipped" in result.output
    # The typo cost its own output and not the next one.
    assert LabelBook.load(IDEA_RUBRIC, tmp_path).samples == [("proposal 1", "generic")]


def test_labelling_a_rubric_that_does_not_exist_names_the_ones_that_do(tmp_path):
    # Labels filed under a misspelled rubric sit in a file nothing reads, and
    # the judge looks uncalibrated forever with no sign of why.
    result = runner.invoke(cli.app, ["label", "idea_quality", "--labels", str(tmp_path)])

    assert result.exit_code == 1
    assert IDEA_RUBRIC in result.output


def test_labelling_an_empty_corpus_says_where_outputs_come_from(tmp_path):
    result = runner.invoke(cli.app, ["label", IDEA_RUBRIC, "--labels", str(tmp_path)])

    assert "founder ideate" in result.output


def test_labelling_stops_at_the_limit_asked_for(tmp_path):
    a_corpus(tmp_path, outputs=3)

    runner.invoke(
        cli.app,
        ["label", IDEA_RUBRIC, "--labels", str(tmp_path), "--limit", "1"],
        input="specific\nspecific\nspecific\n",
    )

    assert len(LabelBook.load(IDEA_RUBRIC, tmp_path).labelled) == 1


# -- measuring ------------------------------------------------------------


class ScriptedJudgeModel:
    """Answers with fixed labels, in order, and records how it was called."""

    def __init__(self, *labels: str):
        self._labels = list(labels)
        self.calls: list[dict] = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        return kwargs["schema"](label=self._labels[len(self.calls) - 1], reason="because")


def a_labelled_corpus(tmp_path, *hand_labels: str, rubric: str = IDEA_RUBRIC) -> None:
    book = LabelBook(rubric=rubric)
    for index, hand in enumerate(hand_labels):
        output = f"output {index}"
        book = book.collect(output, produced_by="founder ideate")
        scale = (IDEA_NON_GENERICITY if rubric == IDEA_RUBRIC else CRITIQUE_SUBSTANCE).values
        book = book.label(output, hand, scale=scale)
    book.save(tmp_path)


def test_calibrating_with_no_hand_labels_refuses_rather_than_spending_anything(
    wire, monkeypatch, tmp_path
):
    wire()

    result = runner.invoke(cli.app, ["calibrate", IDEA_RUBRIC, "--labels", str(tmp_path)])

    assert result.exit_code == 1
    assert "No hand labels" in result.output


def test_calibrating_records_the_agreement_and_the_judge_behind_it(wire, monkeypatch, tmp_path):
    wire()
    a_labelled_corpus(tmp_path, "specific", "generic")
    monkeypatch.setattr(cli, "build_model", lambda settings, tracer=None: ScriptedJudgeModel("specific", "generic"))

    result = runner.invoke(cli.app, ["calibrate", IDEA_RUBRIC, "--labels", str(tmp_path)])

    stored = LabelBook.load(IDEA_RUBRIC, tmp_path).measurement
    assert stored.pairs == (("specific", "specific"), ("generic", "generic"))
    assert stored.judge == judge_fingerprint(IDEA_NON_GENERICITY)
    assert "100%" in result.output


def test_a_measured_agreement_over_too_few_labels_still_reports_no_number(
    wire, monkeypatch, tmp_path
):
    # Perfect agreement across two outputs is noise, and the command says so
    # rather than letting the corpus look finished.
    wire()
    a_labelled_corpus(tmp_path, "specific", "specific")
    monkeypatch.setattr(
        cli, "build_model", lambda settings, tracer=None: ScriptedJudgeModel("specific", "specific")
    )

    result = runner.invoke(cli.app, ["calibrate", IDEA_RUBRIC, "--labels", str(tmp_path)])

    assert "Not trusted" in result.output
    assert str(MINIMUM_HAND_LABELS) in result.output


def test_the_disagreements_are_printed_because_that_is_what_gets_fixed(
    wire, monkeypatch, tmp_path
):
    wire()
    a_labelled_corpus(tmp_path, "generic")
    monkeypatch.setattr(cli, "build_model", lambda settings, tracer=None: ScriptedJudgeModel("specific"))

    result = runner.invoke(cli.app, ["calibrate", IDEA_RUBRIC, "--labels", str(tmp_path)])

    assert "you said generic, it said specific" in result.output


def test_the_critique_rubric_is_graded_from_the_lane_the_critic_was_not_using(
    wire, monkeypatch, tmp_path
):
    # The Critic runs contrarian, so its judge must run the default lane. A
    # judge sharing the Critic's model is the correlated blind spot spec 4.6
    # exists to prevent, and nothing downstream would notice.
    wire()
    a_labelled_corpus(tmp_path, "specific", rubric=CRITIQUE_RUBRIC)
    models: list[ScriptedJudgeModel] = []
    monkeypatch.setattr(
        cli,
        "build_model",
        lambda settings, tracer=None: models.append(m := ScriptedJudgeModel("specific")) or m,
    )

    runner.invoke(cli.app, ["calibrate", CRITIQUE_RUBRIC, "--labels", str(tmp_path)])

    assert models[0].calls[0]["lane"] is Lane.DEFAULT


# -- status ---------------------------------------------------------------


def test_the_status_says_how_many_more_labels_each_rubric_needs(tmp_path):
    # "Uncalibrated" is true every day until suddenly it is not, and never
    # tells anybody how much labelling is left.
    a_labelled_corpus(tmp_path, "specific", "generic")

    result = runner.invoke(cli.app, ["calibration", "--labels", str(tmp_path)])

    assert f"2 of 2 collected outputs labelled; {MINIMUM_HAND_LABELS} labels needed" in result.output
    assert "never measured" in result.output
    assert IDEA_RUBRIC in result.output
    assert CRITIQUE_RUBRIC in result.output


def test_the_status_of_an_untouched_corpus_reports_nothing_calibrated(tmp_path):
    result = runner.invoke(cli.app, ["calibration", "--labels", str(tmp_path)])

    assert result.exit_code == 0
    assert "never measured" in result.output
    assert "✓" not in result.output

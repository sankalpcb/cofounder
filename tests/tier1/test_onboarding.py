"""The interview, against a fake model and the in-memory store.

The assertions are about the failure mode: a profile of plausible generalities
the founder never said. A fact that cannot quote the answer must not survive,
an inference must not masquerade as a statement, and a fact about money must
not outlive the month it was true in.
"""

import uuid
from datetime import datetime, timedelta, timezone

from founder.agents.onboarding import (
    OPENING_QUESTIONS,
    AGENT_NAME,
    Extraction,
    ExtractedFact,
    Onboarding,
)
from founder.memory.inmemory import InMemoryStore
from founder.memory.records import FactKind, Role

NOW = datetime(2026, 8, 16, tzinfo=timezone.utc)

ANSWER = "I shipped a payments integration used by 200 dental clinics last year."


class FakeModel:
    """Returns canned extractions, and records what it was asked."""

    def __init__(self, *extractions: Extraction) -> None:
        self._extractions = list(extractions)
        self.prompts: list[str] = []
        self.schemas: list[type] = []

    def structured(self, *, schema, user, **kwargs):
        self.prompts.append(user)
        self.schemas.append(schema)
        if self._extractions:
            return self._extractions.pop(0)
        return Extraction(facts=[])


def a_fact(**overrides) -> ExtractedFact:
    kwargs = dict(
        kind=FactKind.SKILL,
        value="shipped a payments integration used by 200 dental clinics",
        evidence_span="shipped a payments integration used by 200 dental clinics",
        inferred=False,
        confidence=0.95,
        expires_in_days=None,
    )
    kwargs.update(overrides)
    return ExtractedFact(**kwargs)


def run(model, *, answer=ANSWER, store=None, **kwargs):
    store = store or InMemoryStore()
    founder = store.ensure_founder("test")
    agent = Onboarding(model=model, store=store, **kwargs)
    result = agent.run(founder_id=founder, ask=lambda question: answer, now=NOW)
    return store, founder, result


def test_a_quoted_fact_is_stored_with_the_founder_as_its_source():
    store, founder, result = run(FakeModel(Extraction(facts=[a_fact()])))

    assert result.saved[0].source == "stated_by_founder"
    assert store.profile_facts(founder, now=NOW)[0].value == (
        "shipped a payments integration used by 200 dental clinics"
    )


def test_a_fact_the_founder_did_not_say_is_discarded_and_reported():
    # The failure this agent exists to prevent: a plausible generality that
    # fits anybody, attributed to a founder who never said it.
    invented = a_fact(value="deep expertise in AI", evidence_span="I have deep expertise in AI")

    store, founder, result = run(FakeModel(Extraction(facts=[invented])))

    assert result.saved == []
    assert result.discarded == [invented]
    assert store.profile_facts(founder, now=NOW) == []


def test_an_inference_is_labelled_and_capped():
    guess = a_fact(value="comfortable selling to clinics", inferred=True, confidence=0.99)

    _, _, result = run(FakeModel(Extraction(facts=[guess])))

    assert result.saved[0].source == f"inferred:{AGENT_NAME}"
    assert result.saved[0].confidence == 0.7


def test_a_money_fact_expires_even_when_the_model_gives_no_horizon():
    # "Six months of runway" is true in March and dangerous in September.
    runway = a_fact(
        kind=FactKind.CAPITAL,
        value="6 months of runway",
        evidence_span="shipped a payments integration",
        expires_in_days=None,
    )

    _, _, result = run(FakeModel(Extraction(facts=[runway])))

    assert result.saved[0].stale_after == NOW + timedelta(days=90)


def test_a_stated_horizon_is_honoured():
    runway = a_fact(
        kind=FactKind.CAPITAL,
        value="funded through March",
        evidence_span="shipped a payments integration",
        expires_in_days=200,
    )

    _, _, result = run(FakeModel(Extraction(facts=[runway])))

    assert result.saved[0].stale_after == NOW + timedelta(days=200)


def test_a_skill_does_not_expire():
    _, _, result = run(FakeModel(Extraction(facts=[a_fact()])))

    assert result.saved[0].stale_after is None


def test_every_kind_of_fact_is_asked_about():
    model = FakeModel()

    _, _, result = run(model)

    assert result.questions_asked == len(OPENING_QUESTIONS)


def test_a_follow_up_is_asked_but_the_interview_still_ends():
    # A model that always wants one more question would interview forever.
    model = FakeModel(*[Extraction(facts=[], follow_up="Say more?") for _ in range(20)])

    _, _, result = run(model, max_questions=7)

    assert result.questions_asked == 7


def test_a_skipped_question_costs_nothing():
    # Calling the model on an empty answer invites it to fill the silence.
    model = FakeModel()

    _, _, result = run(model, answer="   ")

    assert model.prompts == []
    assert result.saved == []


def test_the_interview_is_recorded_as_it_happens():
    # The transcript is what a later session recalls, so it is written turn by
    # turn rather than at the end: an abandoned interview still leaves memory
    # better off than it was.
    store, founder, _ = run(FakeModel())

    turns = store.turns(founder, limit=50)
    assert any(turn.role is Role.AGENT and turn.agent == AGENT_NAME for turn in turns)
    assert any(turn.role is Role.FOUNDER and ANSWER in turn.body for turn in turns)


def test_the_model_sees_the_question_it_asked_alongside_the_answer():
    # An answer without its question is ambiguous: "two evenings a week" is a
    # constraint or a commitment depending on what was asked.
    model = FakeModel()

    run(model)

    # Index 1, not 0: the first opener collects links and never reaches a model.
    assert OPENING_QUESTIONS[1][1] in model.prompts[0]
    assert ANSWER in model.prompts[0]


def test_the_schema_the_model_sees_carries_the_rules_it_must_follow():
    # A rule the model cannot see is a rule it will not follow, so the fields
    # that matter are required in the schema rather than checked afterwards.
    schema = Extraction.model_json_schema()
    fact_schema = schema["$defs"]["ExtractedFact"]

    assert set(fact_schema["required"]) >= {"kind", "value", "evidence_span", "inferred", "confidence"}
    assert "verbatim" in fact_schema["properties"]["evidence_span"]["description"]
    assert "whole days" in fact_schema["properties"]["expires_in_days"]["description"]


def test_the_model_is_told_what_every_kind_it_may_choose_means():
    # Bare enum values are not a taxonomy. Asked to classify against them
    # with no definitions, a real model filed "shipped a payments integration"
    # under `network` on one run and `capital` on the next. This iterates the
    # enum rather than a list, so a kind added without a definition fails here.
    described = ExtractedFact.model_json_schema()["properties"]["kind"]["description"]

    for kind in FactKind:
        assert f"{kind.value}:" in described


def test_the_model_is_told_which_kind_a_question_was_fishing_for():
    # The interview knows each opening question's target; the model does not,
    # and that prior is free to pass along.
    model = FakeModel()

    run(model)

    assert "founder's skill" in model.prompts[0]


def test_a_follow_up_carries_no_target_because_it_has_none():
    # Follow-ups queue behind the remaining openers, so every kind is asked
    # about before any thread is pursued in depth. Seven openers, of which the
    # link question never reaches the model, so the follow-up is prompt seven.
    model = FakeModel(Extraction(facts=[], follow_up="Which of those did you own end to end?"))

    run(model, max_questions=8)

    assert len(model.prompts) == 7
    assert "was asked to learn about" not in model.prompts[6]


def test_the_links_answer_is_stored_without_asking_the_model():
    # A URL in an answer is a URL. There is no judgement to delegate, and a
    # model that alters one character produces a link that resolves to nothing.
    model = FakeModel()

    store, founder, result = run(
        model,
        answer="https://linkedin.com/in/me and https://github.com/me",
        max_questions=1,
    )

    assert model.prompts == []
    assert [f.value for f in result.saved] == [
        "https://linkedin.com/in/me",
        "https://github.com/me",
    ]
    assert {f.kind for f in result.saved} == {FactKind.LINK}


def test_a_stored_link_is_the_founders_own_statement_at_full_confidence():
    _, _, result = run(FakeModel(), answer="https://github.com/me", max_questions=1)

    assert result.saved[0].source == "stated_by_founder"
    assert result.saved[0].confidence == 1.0
    assert result.saved[0].stale_after is None


def test_punctuation_around_a_url_is_not_part_of_the_url():
    _, _, result = run(
        FakeModel(),
        answer="I'm at (https://linkedin.com/in/me), and https://example.com/me.",
        max_questions=1,
    )

    assert [f.value for f in result.saved] == [
        "https://linkedin.com/in/me",
        "https://example.com/me",
    ]


def test_the_same_link_given_twice_is_stored_once():
    _, _, result = run(
        FakeModel(),
        answer="https://github.com/me and again https://github.com/me",
        max_questions=1,
    )

    assert len(result.saved) == 1


def test_an_answer_with_no_link_in_it_stores_nothing_and_costs_nothing():
    # Prose is not a URL. The alternative — handing it to the model to find one
    # — is how "my LinkedIn" becomes a plausible invented profile URL.
    model = FakeModel()

    _, _, result = run(model, answer="I don't really use LinkedIn", max_questions=1)

    assert result.saved == []
    assert model.prompts == []


def test_the_interview_asks_for_links_before_anything_else():
    asked: list[str] = []
    store = InMemoryStore()
    Onboarding(model=FakeModel(), store=store, max_questions=2).run(
        founder_id=store.ensure_founder("test"),
        ask=lambda question: asked.append(question) or "",
        now=NOW,
    )

    assert "Paste the URLs" in asked[0]
    assert "About and experience" in asked[1]


def test_the_paste_question_is_mined_for_skills_like_any_other_answer():
    # The question the input fix exists for: a pasted profile is long, and it
    # is the founder's own account of what they have shipped.
    model = FakeModel(Extraction(facts=[a_fact()]))

    _, _, result = run(model, max_questions=2)

    assert "About and experience" in model.prompts[0]
    assert "founder's skill" in model.prompts[0]
    assert [f.kind for f in result.saved] == [FactKind.SKILL]


def test_an_abandoned_interview_keeps_what_it_already_learned():
    # Ctrl-D at question three must not cost the founder questions one and two.
    from founder.agents.onboarding import Abandoned

    store = InMemoryStore()
    founder = store.ensure_founder("test")
    asked: list[str] = []

    def ask(question: str) -> str:
        asked.append(question)
        if len(asked) == 3:
            raise Abandoned
        # Question one collects links, question two is mined by the model, so
        # each of the two answered questions leaves exactly one fact behind.
        return "https://github.com/me" if len(asked) == 1 else ANSWER

    result = Onboarding(model=FakeModel(*[Extraction(facts=[a_fact()])] * 5), store=store).run(
        founder_id=founder, ask=ask, now=NOW
    )

    assert result.questions_asked == 2
    assert len(result.saved) == 2
    assert len(store.profile_facts(founder, now=NOW)) == 2

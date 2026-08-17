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
    Abandoned,
    Extraction,
    ExtractedFact,
    Onboarding,
)
from founder.memory.inmemory import InMemoryStore
from founder.memory.records import FactKind, Role
from founder.tools.extract import ExtractOutcome, Page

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
    # about before any thread is pursued in depth. Counted off the openers
    # rather than written as a literal: the link question never reaches the
    # model, so the follow-up is the prompt after the rest of them, and a
    # seventh opening question should move this test rather than break it.
    to_the_model = len(OPENING_QUESTIONS) - 1
    model = FakeModel(Extraction(facts=[], follow_up="Which of those did you own end to end?"))

    run(model, max_questions=len(OPENING_QUESTIONS) + 1)

    assert len(model.prompts) == to_the_model + 1
    assert "was asked to learn about" not in model.prompts[to_the_model]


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
    assert "actually built or shipped" in asked[1]


def test_a_pasted_profile_is_mined_for_skills_like_any_other_answer():
    # The fallback still has to earn its place: what the founder pastes when a
    # link could not be read is long, and it is their own account of what they
    # have shipped.
    model = FakeModel(Extraction(facts=[a_fact()]))
    extractor = FakeExtractor(ExtractOutcome(failed=[LINK]))

    store = InMemoryStore()
    founder = store.ensure_founder("test")
    answers = iter([LINK, ANSWER])
    result = Onboarding(model=model, store=store, extractor=extractor, max_questions=2).run(
        founder_id=founder, ask=lambda question: next(answers), now=NOW
    )

    assert "founder's skill" in model.prompts[0]
    assert [f.kind for f in result.saved] == [FactKind.LINK, FactKind.SKILL]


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


# -- links the system reads for itself -------------------------------------

LINK = "https://linkedin.com/in/me"
PAGE_BODY = f"## About\n{ANSWER}"


class FakeExtractor:
    """Returns a canned outcome, and records the URLs it was handed."""

    def __init__(self, outcome: ExtractOutcome) -> None:
        self._outcome = outcome
        self.calls: list[list[str]] = []

    def extract(self, urls: list[str]) -> ExtractOutcome:
        self.calls.append(urls)
        return self._outcome


class RecordingStore(InMemoryStore):
    """The real in-memory store, plus a note of every page cached through it."""

    def __init__(self) -> None:
        super().__init__()
        self.saved_sources: list[dict] = []

    def save_source(self, **kwargs):
        self.saved_sources.append(kwargs)
        return super().save_source(**kwargs)


def a_page(url: str = LINK, body: str = PAGE_BODY) -> Page:
    return Page(url=url, title="Me", body=body)


def test_the_founder_is_no_longer_asked_to_paste_their_own_profile():
    # The question the system can answer for itself, by reading the URL it
    # was already given.
    assert not any("paste all of it" in question for _, question in OPENING_QUESTIONS)


def test_the_links_the_founder_gave_are_the_ones_fetched():
    extractor = FakeExtractor(ExtractOutcome(pages=[a_page()]))

    run(FakeModel(), answer=f"I'm at {LINK}", extractor=extractor, max_questions=1)

    assert extractor.calls == [[LINK]]


def test_a_fetched_page_is_cached_so_a_second_run_need_not_refetch_it():
    store = RecordingStore()
    extractor = FakeExtractor(ExtractOutcome(pages=[a_page()]))

    run(FakeModel(), answer=LINK, store=store, extractor=extractor, max_questions=1)

    assert store.saved_sources[0]["url"] == LINK
    assert store.saved_sources[0]["body"] == PAGE_BODY


def test_a_fact_read_off_a_page_cites_the_page_rather_than_the_founder():
    # The founder did not say this in the interview; a page they wrote did.
    # Recording it as `stated_by_founder` would credit the interview with a
    # provenance it does not have.
    extractor = FakeExtractor(ExtractOutcome(pages=[a_page()]))

    _, _, result = run(
        FakeModel(Extraction(facts=[a_fact()])),
        answer=LINK,
        extractor=extractor,
        max_questions=1,
    )

    skills = [fact for fact in result.saved if fact.kind is FactKind.SKILL]
    assert [fact.source for fact in skills] == [LINK]


def test_a_fact_a_page_does_not_support_is_discarded_like_any_other():
    # The groundedness rule is the same whoever produced the text: a quote
    # that is not on the page is an invention, however plausible it reads.
    invented = a_fact(value="deep expertise in AI", evidence_span="I have deep expertise in AI")
    extractor = FakeExtractor(ExtractOutcome(pages=[a_page()]))

    _, _, result = run(
        FakeModel(Extraction(facts=[invented])),
        answer=LINK,
        extractor=extractor,
        max_questions=1,
    )

    assert [fact.kind for fact in result.saved] == [FactKind.LINK]
    assert result.discarded == [invented]


def test_a_link_that_could_not_be_read_is_the_one_the_founder_is_asked_about():
    extractor = FakeExtractor(ExtractOutcome(failed=[LINK]))
    asked: list[str] = []

    store = InMemoryStore()
    founder = store.ensure_founder("test")
    Onboarding(model=FakeModel(), store=store, extractor=extractor, max_questions=2).run(
        founder_id=founder,
        ask=lambda question: asked.append(question) or LINK,
        now=NOW,
    )

    assert LINK in asked[1]
    assert "paste" in asked[1].lower()


def test_a_link_that_was_read_is_not_asked_about_again():
    extractor = FakeExtractor(ExtractOutcome(pages=[a_page()]))
    asked: list[str] = []

    store = InMemoryStore()
    founder = store.ensure_founder("test")
    Onboarding(model=FakeModel(), store=store, extractor=extractor, max_questions=2).run(
        founder_id=founder,
        ask=lambda question: asked.append(question) or LINK,
        now=NOW,
    )

    assert "paste" not in asked[1].lower()


def test_without_an_extractor_the_founder_is_asked_to_paste():
    # No Tavily key configured. Onboarding degrades to the question it used
    # to ask rather than losing the profile entirely.
    asked: list[str] = []

    store = InMemoryStore()
    founder = store.ensure_founder("test")
    Onboarding(model=FakeModel(), store=store, max_questions=2).run(
        founder_id=founder,
        ask=lambda question: asked.append(question) or LINK,
        now=NOW,
    )

    assert "paste" in asked[1].lower()


def test_a_founder_with_no_links_is_not_asked_to_paste_what_does_not_exist():
    extractor = FakeExtractor(ExtractOutcome())
    asked: list[str] = []

    store = InMemoryStore()
    founder = store.ensure_founder("test")
    Onboarding(model=FakeModel(), store=store, extractor=extractor, max_questions=2).run(
        founder_id=founder,
        ask=lambda question: asked.append(question) or "I don't have anything online",
        now=NOW,
    )

    assert extractor.calls == [[]]
    assert "paste" not in asked[1].lower()


class BrokenExtractor:
    def extract(self, urls: list[str]) -> ExtractOutcome:
        raise RuntimeError("502 Bad Gateway")


def test_an_extractor_that_falls_over_costs_the_founder_a_question_not_the_interview():
    # Tavily being down is not a reason to lose an interview the founder is
    # halfway through. The links they gave are already stored; what could not
    # be read becomes the question it would have been with no key at all.
    asked: list[str] = []

    store = InMemoryStore()
    founder = store.ensure_founder("test")
    result = Onboarding(
        model=FakeModel(), store=store, extractor=BrokenExtractor(), max_questions=2
    ).run(
        founder_id=founder,
        ask=lambda question: asked.append(question) or LINK,
        now=NOW,
    )

    assert [fact.kind for fact in result.saved] == [FactKind.LINK]
    assert LINK in asked[1]
    assert "paste" in asked[1].lower()


# -- resuming an interview that was walked away from ------------------------


def test_a_second_run_does_not_ask_again_what_was_already_answered():
    # The founder who quit at question three comes back. Re-asking what they
    # already sat through is the surest way to make them quit again.
    store = InMemoryStore()
    founder = store.ensure_founder("test")
    first: list[str] = []

    def stop_after_two(question: str) -> str:
        first.append(question)
        if len(first) == 3:
            raise Abandoned
        return ANSWER

    Onboarding(model=FakeModel(), store=store).run(
        founder_id=founder, ask=stop_after_two, now=NOW
    )

    resumed: list[str] = []
    Onboarding(model=FakeModel(), store=store).run(
        founder_id=founder,
        ask=lambda question: resumed.append(question) or ANSWER,
        now=NOW,
    )

    assert first[:2] == [question for _, question in OPENING_QUESTIONS[:2]]
    assert resumed[: len(OPENING_QUESTIONS) - 2] == [
        question for _, question in OPENING_QUESTIONS[2:]
    ]


def test_the_question_abandoned_on_is_asked_again_because_it_was_never_answered():
    # Abandoning happens before the turn is written, so the question the
    # founder walked away from is still owed rather than counted as done.
    store = InMemoryStore()
    founder = store.ensure_founder("test")
    first: list[str] = []

    def stop_at_the_third(question: str) -> str:
        first.append(question)
        if len(first) == 3:
            raise Abandoned
        return ANSWER

    Onboarding(model=FakeModel(), store=store).run(
        founder_id=founder, ask=stop_at_the_third, now=NOW
    )

    resumed: list[str] = []
    Onboarding(model=FakeModel(), store=store).run(
        founder_id=founder,
        ask=lambda question: resumed.append(question) or ANSWER,
        now=NOW,
    )

    assert resumed[0] == first[2]


def test_a_question_the_founder_skipped_is_not_asked_again():
    # An empty answer still writes the agent's turn: the founder declined,
    # and a resume that re-asks what they declined punishes them for coming
    # back.
    store = InMemoryStore()
    founder = store.ensure_founder("test")

    Onboarding(model=FakeModel(), store=store, max_questions=2).run(
        founder_id=founder, ask=lambda question: "", now=NOW
    )

    resumed: list[str] = []
    Onboarding(model=FakeModel(), store=store).run(
        founder_id=founder,
        ask=lambda question: resumed.append(question) or "",
        now=NOW,
    )

    assert resumed == [question for _, question in OPENING_QUESTIONS[2:]]


def test_a_finished_interview_asks_nothing_the_second_time():
    store = InMemoryStore()
    founder = store.ensure_founder("test")
    run(FakeModel(), store=store)

    _, _, result = run(FakeModel(), store=store)

    assert result.questions_asked == 0


def test_another_agents_turns_do_not_count_as_interview_questions():
    # The transcript is shared. A dossier headline that happened to match an
    # opener would silently cost the founder that question.
    store = InMemoryStore()
    founder = store.ensure_founder("test")
    store.append_turn(
        founder_id=founder,
        role=Role.AGENT,
        body=OPENING_QUESTIONS[1][1],
        agent="market_research",
    )

    asked: list[str] = []
    Onboarding(model=FakeModel(), store=store).run(
        founder_id=founder,
        ask=lambda question: asked.append(question) or ANSWER,
        now=NOW,
    )

    assert OPENING_QUESTIONS[1][1] in asked


# -- saying why a link could not be read ------------------------------------


def _ask_recording(asked: list[str], answer: str = LINK):
    def ask(question: str) -> str:
        asked.append(question)
        return answer

    return ask


def test_a_broken_extractor_says_what_broke():
    # "I could not read your LinkedIn" is the same sentence for a dead page,
    # an expired key and a timeout. Told which, the founder can fix the two
    # that are fixable instead of pasting round the problem forever.
    asked: list[str] = []
    store = InMemoryStore()

    Onboarding(
        model=FakeModel(), store=store, extractor=BrokenExtractor(), max_questions=2
    ).run(founder_id=store.ensure_founder("test"), ask=_ask_recording(asked), now=NOW)

    assert "502 Bad Gateway" in asked[1]


def test_a_missing_key_is_named_as_the_reason():
    # The likeliest cause, and the one the founder can do something about.
    asked: list[str] = []
    store = InMemoryStore()

    Onboarding(model=FakeModel(), store=store, max_questions=2).run(
        founder_id=store.ensure_founder("test"), ask=_ask_recording(asked), now=NOW
    )

    assert "TAVILY_API_KEY" in asked[1]


def test_a_page_tavily_simply_could_not_fetch_offers_no_excuse_it_does_not_have():
    # Tavily reported the URL as failed without saying why. Inventing a reason
    # would be worse than the bare sentence.
    asked: list[str] = []
    store = InMemoryStore()

    Onboarding(
        model=FakeModel(),
        store=store,
        extractor=FakeExtractor(ExtractOutcome(failed=[LINK])),
        max_questions=2,
    ).run(founder_id=store.ensure_founder("test"), ask=_ask_recording(asked), now=NOW)

    assert "(" not in asked[1]


def test_a_reason_too_long_to_read_is_cut_short():
    # Some clients put a whole response body in the exception. A question the
    # founder has to scroll is a question they will not answer.
    class Verbose:
        def extract(self, urls):
            raise RuntimeError("x" * 500)

    asked: list[str] = []
    store = InMemoryStore()

    Onboarding(model=FakeModel(), store=store, extractor=Verbose(), max_questions=2).run(
        founder_id=store.ensure_founder("test"), ask=_ask_recording(asked), now=NOW
    )

    assert len(asked[1]) < 400


def test_market_is_one_of_the_things_worth_knowing():
    assert FactKind.MARKET.value == "market"


def test_every_fact_kind_the_enum_offers_is_defined_in_the_glossary():
    # The invariant FACT_KIND_GLOSSARY's own comment describes: an undefined
    # choice sitting in a list of defined ones is the bug it was written for.
    from founder.memory.records import FACT_KIND_GLOSSARY

    missing = [kind.value for kind in FactKind if f"{kind.value}:" not in FACT_KIND_GLOSSARY]

    assert missing == []


def test_the_interview_asks_which_market():
    kinds = [kind for kind, _ in OPENING_QUESTIONS]

    assert FactKind.MARKET in kinds


def test_the_market_question_permits_having_no_geography():
    # Without this clause a founder building something global invents a city to
    # satisfy the question, and a wrong market fact narrows every SAM the
    # system will ever compute for them.
    question = next(text for kind, text in OPENING_QUESTIONS if kind is FactKind.MARKET)

    assert "if it does not" in question


def test_the_openers_still_fit_inside_the_default_ceiling():
    from founder.agents.onboarding import DEFAULT_MAX_QUESTIONS

    assert len(OPENING_QUESTIONS) <= DEFAULT_MAX_QUESTIONS

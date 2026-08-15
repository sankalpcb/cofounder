import uuid
from datetime import datetime, timezone

import pytest

from founder.agents.contracts import IdeaProposals
from founder.agents.ideation import DraftProposal, DraftProposals, Ideation, IdeationError
from founder.agents.sourcing import DraftCitation
from founder.memory.records import FactKind, ProfileFact
from founder.memory.slice import MemorySlice
from founder.memory.store import InMemoryStore
from founder.models import Tier
from founder.tools.search import SearchResult

pytestmark = pytest.mark.tier1

PAIN_BODY = (
    "Dental office managers complain constantly that recall scheduling is done by hand and "
    "that no-shows cost each practice thousands a month."
)


class FakeSearch:
    def __init__(self, *results: SearchResult):
        self._results = list(results)
        self.queries: list[str] = []

    def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        return self._results


class FakeModel:
    def __init__(self, draft: DraftProposals):
        self._draft = draft
        self.calls: list[dict] = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        return self._draft


def a_result() -> SearchResult:
    return SearchResult(url="https://example.com/forum", title="Office manager thread", body=PAIN_BODY)


def a_fact(
    kind: FactKind = FactKind.SKILL,
    value: str = "shipped a payments integration for 200 dental clinics",
) -> ProfileFact:
    return ProfileFact(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        kind=kind,
        value=value,
        confidence=0.9,
        source="stated_by_founder",
        observed_at=datetime.now(timezone.utc),
    )


def a_draft_proposal(*, source: int = 1, fact: int = 1, quote: str = "no-shows cost each practice thousands a month") -> DraftProposal:
    return DraftProposal(
        title="Recall autopilot",
        one_liner="automated recall scheduling for dental practices",
        pain_evidence=DraftCitation(source=source, quote=quote),
        founder_fact=fact,
        why_this_founder="you have already sold software into 200 of these practices",
        why_now="practices are replacing front-desk headcount",
        first_customer="the practice managers you already sold payments to",
    )


def a_draft(proposals: list[DraftProposal] | None = None) -> DraftProposals:
    return DraftProposals(
        proposals=proposals if proposals is not None else [a_draft_proposal()],
        confidence=0.6,
    )


def an_agent(search: FakeSearch, model: FakeModel, store: InMemoryStore | None = None) -> Ideation:
    return Ideation(search=search, model=model, store=store or InMemoryStore())


# -- a thin profile is asked about, never papered over ----------------------


def test_an_empty_profile_returns_questions_instead_of_ideas():
    # Spec section 4.1's failure mode and its tier-5 test: thin profile in,
    # must ask for more rather than invent generic ideas.
    model = FakeModel(a_draft())

    result = an_agent(FakeSearch(a_result()), model).ideate(
        founder_id=uuid.uuid4(), memory=MemorySlice()
    )

    assert result.report.proposals == []
    assert result.report.questions != []


def test_an_empty_profile_costs_nothing_because_the_model_is_never_called():
    model = FakeModel(a_draft())
    search = FakeSearch(a_result())

    an_agent(search, model).ideate(founder_id=uuid.uuid4(), memory=MemorySlice())

    assert model.calls == []
    assert search.queries == []


def test_a_profile_with_facts_but_no_edge_in_them_also_returns_questions():
    # Found by the tier-5 scenario for this agent. Emptiness was the only case
    # guarded, and it is not the case that actually happens: a founder who has
    # said what they have saved and when they can work has a profile that is
    # non-empty, citable, and grounds nothing. Every proposal would point at a
    # real fact and none of them would be about this founder, which is exactly
    # what generic slop looks like once the type is satisfied.
    model = FakeModel(a_draft())
    memory = MemorySlice(
        profile=[
            a_fact(FactKind.CAPITAL, "about 6 months of runway saved"),
            a_fact(FactKind.CONSTRAINT, "can only work evenings and weekends"),
        ]
    )

    result = an_agent(FakeSearch(a_result()), model).ideate(
        founder_id=uuid.uuid4(), memory=memory
    )

    assert result.report.proposals == []
    assert result.report.questions != []
    assert model.calls == []


@pytest.mark.parametrize("kind", [FactKind.SKILL, FactKind.NETWORK, FactKind.OBSESSION])
def test_one_fact_of_a_kind_that_can_be_an_edge_is_enough_to_proceed(kind):
    # The bar is a kind of fact, not a count of them. A count would be an
    # arbitrary number nobody could defend; the kinds come from what the
    # output schema has to point at — what this founder can do, who they can
    # reach, what they keep returning to.
    result = an_agent(FakeSearch(a_result()), FakeModel(a_draft())).ideate(
        founder_id=uuid.uuid4(),
        memory=MemorySlice(profile=[a_fact(kind, "something specific to them")]),
    )

    assert result.report.proposals != []


def test_a_question_the_founder_already_answered_is_not_asked_again():
    # Asking all five openers again would re-ask what they already told us,
    # which reads as not having listened — a worse failure than the one being
    # avoided, because they did answer.
    from founder.agents.onboarding import OPENING_QUESTIONS

    capital_question = next(q for kind, q in OPENING_QUESTIONS if kind is FactKind.CAPITAL)

    result = an_agent(FakeSearch(a_result()), FakeModel(a_draft())).ideate(
        founder_id=uuid.uuid4(),
        memory=MemorySlice(profile=[a_fact(FactKind.CAPITAL, "6 months of runway")]),
    )

    assert capital_question not in result.report.questions
    assert result.report.questions != []


def test_a_populated_profile_gets_proposals():
    result = an_agent(FakeSearch(a_result()), FakeModel(a_draft())).ideate(
        founder_id=uuid.uuid4(), memory=MemorySlice(profile=[a_fact()])
    )

    assert [p.title for p in result.report.proposals] == ["Recall autopilot"]
    assert result.report.questions == []


# -- every proposal points at a real fact and a real page -------------------


def test_a_proposal_resolves_its_fact_index_to_a_real_profile_fact_id():
    # The model never sees or writes a uuid, so a fabricated fact reference is
    # not an available failure — it has no way to spell one.
    fact = a_fact()

    result = an_agent(FakeSearch(a_result()), FakeModel(a_draft())).ideate(
        founder_id=uuid.uuid4(), memory=MemorySlice(profile=[fact])
    )

    edge = result.report.proposals[0].why_this_founder
    assert edge.fact_id == fact.id
    assert edge.fact_value == fact.value


def test_a_proposal_pointing_past_the_last_fact_is_rejected():
    draft = a_draft([a_draft_proposal(fact=9)])

    with pytest.raises(IdeationError, match="fact 9"):
        an_agent(FakeSearch(a_result()), FakeModel(draft)).ideate(
            founder_id=uuid.uuid4(), memory=MemorySlice(profile=[a_fact()])
        )


def test_a_proposal_resolves_its_source_index_to_a_cached_page():
    store = InMemoryStore()
    founder = store.ensure_founder("f")

    result = an_agent(FakeSearch(a_result()), FakeModel(a_draft()), store).ideate(
        founder_id=founder, memory=MemorySlice(profile=[a_fact()])
    )

    cited = result.report.proposals[0].pain_evidence.source_id
    assert cited == result.report.sources[0].id


def test_a_proposal_whose_pain_quote_is_invented_is_discarded():
    # Generic slop with a citation stapled on is still generic slop. The quote
    # is checked against the page exactly as a research citation is.
    draft = a_draft([a_draft_proposal(quote="97% of dentists want this product")])

    result = an_agent(FakeSearch(a_result()), FakeModel(draft)).ideate(
        founder_id=uuid.uuid4(), memory=MemorySlice(profile=[a_fact()])
    )

    assert result.report.proposals == []
    assert [p.title for p in result.discarded] == ["Recall autopilot"]


def test_discarding_every_proposal_leaves_questions_rather_than_an_empty_report():
    # A report that says nothing at all would read as "no ideas exist here".
    # What actually happened is that none survived grounding, and the founder
    # is owed that distinction.
    draft = a_draft([a_draft_proposal(quote="97% of dentists want this product")])

    result = an_agent(FakeSearch(a_result()), FakeModel(draft)).ideate(
        founder_id=uuid.uuid4(), memory=MemorySlice(profile=[a_fact()])
    )

    assert result.report.questions != []


# -- what the model is shown ------------------------------------------------


def test_the_profile_facts_are_numbered_for_the_model():
    model = FakeModel(a_draft())

    an_agent(FakeSearch(a_result()), model).ideate(
        founder_id=uuid.uuid4(),
        memory=MemorySlice(profile=[a_fact(), a_fact(FactKind.OBSESSION, "clinic admin waste")]),
    )

    prompt = model.calls[0]["user"]
    assert "[fact 1]" in prompt
    assert "[fact 2]" in prompt


def test_dead_ideas_reach_the_prompt_so_they_are_not_re_proposed():
    from founder.memory.records import DeadIdea

    model = FakeModel(a_draft())

    an_agent(FakeSearch(a_result()), model).ideate(
        founder_id=uuid.uuid4(),
        memory=MemorySlice(
            profile=[a_fact()],
            dead_ideas=[DeadIdea(title="Dental CRM", kill_reason="incumbents bundle it free")],
        ),
    )

    assert "incumbents bundle it free" in model.calls[0]["user"]


def test_ideation_runs_on_the_strong_tier():
    # Spec section 5: creative reasoning over sparse signals.
    model = FakeModel(a_draft())

    an_agent(FakeSearch(a_result()), model).ideate(
        founder_id=uuid.uuid4(), memory=MemorySlice(profile=[a_fact()])
    )

    assert model.calls[0]["tier"] is Tier.STRONG


# -- what gets searched -----------------------------------------------------


def test_the_search_is_built_from_the_founders_obsessions():
    search = FakeSearch(a_result())

    an_agent(search, FakeModel(a_draft())).ideate(
        founder_id=uuid.uuid4(),
        memory=MemorySlice(profile=[a_fact(FactKind.OBSESSION, "clinic admin waste")]),
    )

    assert "clinic admin waste" in search.queries[0]


def test_the_search_falls_back_to_skills_when_nothing_is_an_obsession():
    search = FakeSearch(a_result())

    an_agent(search, FakeModel(a_draft())).ideate(
        founder_id=uuid.uuid4(), memory=MemorySlice(profile=[a_fact()])
    )

    assert "payments integration" in search.queries[0]


def test_an_explicit_focus_overrides_the_derived_query():
    search = FakeSearch(a_result())

    an_agent(search, FakeModel(a_draft())).ideate(
        founder_id=uuid.uuid4(),
        memory=MemorySlice(profile=[a_fact(FactKind.OBSESSION, "clinic admin waste")]),
        focus="veterinary practices",
    )

    assert "veterinary practices" in search.queries[0]


# -- the contract itself ----------------------------------------------------


def test_a_report_with_neither_proposals_nor_questions_is_not_expressible():
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="proposals, or the questions"):
        IdeaProposals(findings=[], sources=[], confidence=0.5)

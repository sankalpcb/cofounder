import uuid
from datetime import datetime, timezone

import pytest

from founder.agents.contracts import Direction, Strength, Verdict
from founder.agents.critic import Critic, DraftCritique
from founder.agents.sourcing import DraftCitation, DraftFinding
from founder.memory.records import EvidenceItem, FactKind, Idea, IdeaStatus, ProfileFact, Role, ConversationTurn
from founder.memory.slice import MemorySlice
from founder.memory.store import InMemoryStore
from founder.models import Lane, Tier
from founder.tools.search import SearchResult

pytestmark = pytest.mark.tier1

GRAVEYARD_BODY = (
    "Zocdoc competitor Betterdoc shut down in 2023 after failing to sign clinics at a price "
    "that covered its sales cost."
)


class FakeSearch:
    def __init__(self, *results: SearchResult):
        self._results = list(results)
        self.queries: list[str] = []

    def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        return self._results


class FakeModel:
    def __init__(self, draft: DraftCritique):
        self._draft = draft
        self.calls: list[dict] = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        return self._draft


def a_result(body: str = GRAVEYARD_BODY) -> SearchResult:
    return SearchResult(url="https://example.com/postmortem", title="Betterdoc postmortem", body=body)


def an_idea(title: str = "ClinicBook") -> Idea:
    return Idea(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        title=title,
        one_liner="booking software for dental clinics",
        status=IdeaStatus.EXPLORING,
        created_at=datetime.now(timezone.utc),
    )


def a_draft(
    *,
    verdict: Verdict = Verdict.KILL,
    findings: list[DraftFinding] | None = None,
) -> DraftCritique:
    return DraftCritique(
        findings=findings
        if findings is not None
        else [
            DraftFinding(
                claim="a close competitor died on sales cost",
                citations=[DraftCitation(source=1, quote="shut down in 2023 after failing to sign clinics")],
                direction=Direction.REFUTES,
                strength=Strength.SIGNAL,
            )
        ],
        fatal_flaws=["clinics do not switch booking software without a mandate"],
        graveyard_analysis="Betterdoc died at exactly this price point",
        verdict=verdict,
        what_would_change_my_mind="three clinics paying a deposit before the product exists",
        confidence=0.7,
    )


def an_evidence_item(direction: Direction, strength: Strength, idea_id: uuid.UUID) -> EvidenceItem:
    return EvidenceItem(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        idea_id=idea_id,
        claim="a clinic said they would buy",
        direction=direction,
        strength=strength,
        gathered_by="market_research",
        gathered_at=datetime.now(timezone.utc),
    )


def a_critic(search: FakeSearch, model: FakeModel, store: InMemoryStore | None = None) -> Critic:
    return Critic(search=search, model=model, store=store or InMemoryStore())


# -- the contract fights sycophancy ----------------------------------------


def test_a_critique_with_no_fatal_flaws_is_not_expressible():
    # An agent briefed to argue the idea is bad, returning nothing, has not
    # done the job it exists to do.
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        DraftCritique(
            findings=[],
            fatal_flaws=[],
            graveyard_analysis="g",
            verdict=Verdict.PROCEED,
            what_would_change_my_mind="x",
            confidence=0.5,
        )


def test_what_would_change_my_mind_is_required_by_the_schema_not_a_validator():
    # A rule the model cannot see is a rule it will not follow.
    schema = DraftCritique.model_json_schema()

    assert "what_would_change_my_mind" in schema["required"]


def test_the_schema_defines_all_three_verdicts_for_the_model():
    described = DraftCritique.model_json_schema()["properties"]["verdict"]["description"]

    for verdict in Verdict:
        assert verdict.value in described


def test_kill_is_reachable_and_survives_to_the_report():
    result = a_critic(FakeSearch(a_result()), FakeModel(a_draft(verdict=Verdict.KILL))).critique(
        idea=an_idea(), founder_id=uuid.uuid4(), memory=MemorySlice()
    )

    assert result.critique.verdict is Verdict.KILL


# -- defence 1: a context that never sees the enthusiasm --------------------


def test_the_prompt_carries_the_evidence_log():
    idea = an_idea()
    store = InMemoryStore()
    founder = store.ensure_founder("f")
    memory = MemorySlice(
        active_idea=idea,
        evidence=[an_evidence_item(Direction.REFUTES, Strength.PROOF, idea.id)],
    )
    model = FakeModel(a_draft())

    a_critic(FakeSearch(a_result()), model, store).critique(
        idea=idea, founder_id=founder, memory=memory
    )

    assert "a clinic said they would buy" in model.calls[0]["user"]


def test_the_prompt_withholds_the_founder_profile():
    # Spec 4.6, defence 1. A list of the founder's skills is an argument for
    # the idea, and the Critic is the one agent that must not receive one.
    idea = an_idea()
    fact = ProfileFact(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        kind=FactKind.SKILL,
        value="shipped a payments integration for 200 dental clinics",
        confidence=0.9,
        source="stated_by_founder",
        observed_at=datetime.now(timezone.utc),
    )
    model = FakeModel(a_draft())

    a_critic(FakeSearch(a_result()), model).critique(
        idea=idea, founder_id=uuid.uuid4(), memory=MemorySlice(active_idea=idea, profile=[fact])
    )

    assert "payments integration" not in model.calls[0]["user"]


def test_the_prompt_withholds_the_conversation_history():
    # This is where the enthusiasm actually lives.
    idea = an_idea()
    turn = ConversationTurn(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        role=Role.FOUNDER,
        agent=None,
        body="I am so excited about this, it is going to be huge",
        created_at=datetime.now(timezone.utc),
    )
    model = FakeModel(a_draft())

    a_critic(FakeSearch(a_result()), model).critique(
        idea=idea, founder_id=uuid.uuid4(), memory=MemorySlice(active_idea=idea, recent=[turn])
    )

    assert "so excited" not in model.calls[0]["user"]


def test_an_empty_evidence_log_is_stated_rather_than_left_blank():
    idea = an_idea()
    model = FakeModel(a_draft())

    a_critic(FakeSearch(a_result()), model).critique(
        idea=idea, founder_id=uuid.uuid4(), memory=MemorySlice(active_idea=idea)
    )

    assert "no claim here has been tested" in model.calls[0]["user"]


# -- defence 2: a model the orchestrator is not also using ------------------


def test_the_critic_asks_for_the_contrarian_lane():
    model = FakeModel(a_draft())

    a_critic(FakeSearch(a_result()), model).critique(
        idea=an_idea(), founder_id=uuid.uuid4(), memory=MemorySlice()
    )

    assert model.calls[0]["lane"] is Lane.CONTRARIAN
    assert model.calls[0]["tier"] is Tier.STRONG


# -- the search is pointed at disconfirming evidence ------------------------


def test_the_search_looks_for_what_went_wrong_not_for_the_idea():
    search = FakeSearch(a_result())

    a_critic(search, FakeModel(a_draft())).critique(
        idea=an_idea("ClinicBook"), founder_id=uuid.uuid4(), memory=MemorySlice()
    )

    query = search.queries[0]
    assert "ClinicBook" in query
    assert "failed" in query


def test_a_critique_survives_a_search_that_finds_nothing():
    # Market Research refuses without sources because an unsourced dossier is
    # worthless. A critique is not: the evidence log alone is enough to argue
    # from, and refusing here would mean a thin-evidence idea escapes review
    # precisely because nobody has written about it.
    model = FakeModel(a_draft(findings=[]))

    result = a_critic(FakeSearch(), model).critique(
        idea=an_idea(), founder_id=uuid.uuid4(), memory=MemorySlice()
    )

    assert result.critique.verdict is Verdict.KILL
    assert result.critique.sources == []
    assert model.calls != []


def test_an_invented_quote_is_discarded_from_the_critique_too():
    # The Critic is not exempt from grounding. A fabricated reason to kill an
    # idea is as damaging as a fabricated reason to build one.
    draft = a_draft(
        findings=[
            DraftFinding(
                claim="every competitor in this space has folded",
                citations=[DraftCitation(source=1, quote="all fifty competitors folded")],
                direction=Direction.REFUTES,
                strength=Strength.PROOF,
            )
        ]
    )

    result = a_critic(FakeSearch(a_result()), FakeModel(draft)).critique(
        idea=an_idea(), founder_id=uuid.uuid4(), memory=MemorySlice()
    )

    assert result.critique.findings == []
    assert [f.claim for f in result.discarded] == ["every competitor in this space has folded"]


# -- the verdict is checked against the evidence, and reported not rewritten -


def test_a_proceed_verdict_on_no_proof_is_flagged():
    # The sycophancy tell: the Critic waved through an idea that nothing of
    # proof strength supports. Reported rather than overridden — silently
    # rewriting a verdict would make the Critic unfalsifiable in the other
    # direction.
    idea = an_idea()
    memory = MemorySlice(
        active_idea=idea,
        evidence=[an_evidence_item(Direction.SUPPORTS, Strength.ANECDOTE, idea.id) for _ in range(9)],
    )

    result = a_critic(FakeSearch(a_result()), FakeModel(a_draft(verdict=Verdict.PROCEED))).critique(
        idea=idea, founder_id=uuid.uuid4(), memory=memory
    )

    assert result.verdict_outruns_evidence
    assert result.critique.verdict is Verdict.PROCEED


def test_a_proceed_verdict_backed_by_proof_is_not_flagged():
    idea = an_idea()
    memory = MemorySlice(
        active_idea=idea,
        evidence=[an_evidence_item(Direction.SUPPORTS, Strength.PROOF, idea.id)],
    )

    result = a_critic(FakeSearch(a_result()), FakeModel(a_draft(verdict=Verdict.PROCEED))).critique(
        idea=idea, founder_id=uuid.uuid4(), memory=memory
    )

    assert not result.verdict_outruns_evidence


def test_a_kill_verdict_is_never_flagged_as_outrunning_the_evidence():
    # The flag exists to catch going easy. Killing on thin evidence is a
    # different judgement call, and one the founder can already see.
    result = a_critic(FakeSearch(a_result()), FakeModel(a_draft(verdict=Verdict.KILL))).critique(
        idea=an_idea(), founder_id=uuid.uuid4(), memory=MemorySlice()
    )

    assert not result.verdict_outruns_evidence


def test_the_score_is_reported_alongside_the_critique():
    idea = an_idea()
    memory = MemorySlice(
        active_idea=idea,
        evidence=[
            an_evidence_item(Direction.SUPPORTS, Strength.ANECDOTE, idea.id),
            an_evidence_item(Direction.REFUTES, Strength.PROOF, idea.id),
        ],
    )

    result = a_critic(FakeSearch(a_result()), FakeModel(a_draft())).critique(
        idea=idea, founder_id=uuid.uuid4(), memory=memory
    )

    assert result.score.total == 2
    assert result.score.has_proof(Direction.REFUTES)

import uuid
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from founder.agents.contracts import (
    Citation,
    Direction,
    Finding,
    MarketSize,
    ResearchDossier,
    Source,
    Strength,
)
from founder.memory.records import FactKind, ProfileFact
from founder.memory.slice import MemorySlice
from founder.models import Tier
from founder.orchestrator.router import (
    DraftSynthesis,
    Route,
    RoutingError,
    Router,
    Specialist,
    Synthesizer,
)

pytestmark = pytest.mark.tier1


class FakeModel:
    def __init__(self, result):
        self._result = result
        self.calls: list[dict] = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        return self._result


def a_source() -> Source:
    return Source(id=uuid.uuid4(), url="https://example.com/a", fetched_at=datetime.now(timezone.utc))


def a_dossier(claims: list[str]) -> ResearchDossier:
    source = a_source()
    return ResearchDossier(
        findings=[
            Finding(
                claim=claim,
                citations=[Citation(source_id=source.id, quote="q")],
                direction=Direction.SUPPORTS,
                strength=Strength.SIGNAL,
            )
            for claim in claims
        ],
        sources=[source],
        confidence=0.6,
        market_size=MarketSize(low=1e8, high=4e8, uncertainty="no data"),
        incumbents=[],
        why_now="now",
        risks=[],
    )


# -- routing ----------------------------------------------------------------


def test_a_route_must_name_at_least_one_specialist():
    with pytest.raises(ValidationError):
        Route(specialists=[], brief="b", rationale="r")


def test_the_router_cannot_invent_a_specialist_that_does_not_exist():
    # The schema offers enum members, so an eighth specialist is not something
    # the model can spell.
    with pytest.raises(ValidationError):
        Route(specialists=["growth_hacker"], brief="b", rationale="r")


def test_the_schema_explains_what_each_specialist_is_for():
    # Six bare names are not a menu. A router guessing at what "validation"
    # means will send pricing questions to it.
    described = Route.model_json_schema()["properties"]["specialists"]["description"]

    for specialist in Specialist:
        assert specialist.value in described


def test_the_request_reaches_the_router():
    route = Route(specialists=[Specialist.EXECUTION], brief="b", rationale="r")
    model = FakeModel(route)

    Router(model=model).route(request="I'm stuck on pricing")

    assert "I'm stuck on pricing" in model.calls[0]["user"]


def test_the_founder_profile_shapes_the_brief():
    fact = ProfileFact(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        kind=FactKind.SKILL,
        value="shipped a payments integration for 200 dental clinics",
        confidence=0.9,
        source="stated_by_founder",
        observed_at=datetime.now(timezone.utc),
    )
    model = FakeModel(Route(specialists=[Specialist.EXECUTION], brief="b", rationale="r"))

    Router(model=model).route(request="what should I charge", memory=MemorySlice(profile=[fact]))

    assert "200 dental clinics" in model.calls[0]["user"]


def test_routing_runs_on_the_strong_tier():
    # Spec section 5: all run quality routes through the orchestrator.
    model = FakeModel(Route(specialists=[Specialist.CRITIC], brief="b", rationale="r"))

    Router(model=model).route(request="am I wrong about this")

    assert model.calls[0]["tier"] is Tier.STRONG


# -- synthesis --------------------------------------------------------------


def a_draft_synthesis(*, used: list[int] | None = None) -> DraftSynthesis:
    return DraftSynthesis(
        answer="Clinics do spend real money here, but they do not switch easily [1].",
        used_findings=used if used is not None else [1],
        next_step="Call three practice managers this week",
        confidence=0.6,
    )


def test_synthesis_resolves_finding_numbers_to_the_findings_collected():
    dossier = a_dossier(["clinics spend $1,200 a year", "switching costs are high"])

    result = Synthesizer(model=FakeModel(a_draft_synthesis(used=[2]))).synthesize(
        request="is this worth doing", reports=[dossier]
    )

    assert [f.claim for f in result.grounded_in] == ["switching costs are high"]


def test_a_synthesis_citing_a_finding_nobody_reported_is_rejected():
    # The one place an unsourced claim could enter a system where every
    # specialist verifies its own quotes.
    dossier = a_dossier(["clinics spend $1,200 a year"])

    with pytest.raises(RoutingError, match="finding 7"):
        Synthesizer(model=FakeModel(a_draft_synthesis(used=[7]))).synthesize(
            request="is this worth doing", reports=[dossier]
        )


def test_findings_are_numbered_across_every_report_in_one_space():
    first = a_dossier(["clinics spend $1,200 a year"])
    second = a_dossier(["Dentrix owns 60% of the market"])
    model = FakeModel(a_draft_synthesis())

    Synthesizer(model=model).synthesize(request="q", reports=[first, second])

    prompt = model.calls[0]["user"]
    assert "[1] " in prompt and "[2] " in prompt
    assert "Dentrix owns 60% of the market" in prompt


def test_a_repeated_citation_is_counted_once():
    dossier = a_dossier(["clinics spend $1,200 a year"])

    result = Synthesizer(model=FakeModel(a_draft_synthesis(used=[1, 1]))).synthesize(
        request="q", reports=[dossier]
    )

    assert len(result.grounded_in) == 1


def test_a_synthesis_resting_on_nothing_is_reported_as_ungrounded():
    dossier = a_dossier(["clinics spend $1,200 a year"])

    result = Synthesizer(model=FakeModel(a_draft_synthesis(used=[]))).synthesize(
        request="q", reports=[dossier]
    )

    assert not result.is_grounded


def test_reports_with_no_findings_say_so_rather_than_showing_an_empty_list():
    empty = a_dossier([])
    model = FakeModel(a_draft_synthesis(used=[]))

    Synthesizer(model=model).synthesize(request="q", reports=[empty])

    assert "no verified findings" in model.calls[0]["user"]


def test_disagreements_between_specialists_survive_to_the_synthesis():
    # A conflict between the research and the critic is the most useful thing
    # on the page, and averaging it away is the failure to avoid.
    dossier = a_dossier(["clinics spend $1,200 a year"])
    draft = DraftSynthesis(
        answer="a",
        used_findings=[1],
        disagreements=["research says the market is growing; the critic says it is consolidating"],
        next_step="n",
        confidence=0.5,
    )

    result = Synthesizer(model=FakeModel(draft)).synthesize(request="q", reports=[dossier])

    assert result.disagreements == [
        "research says the market is growing; the critic says it is consolidating"
    ]

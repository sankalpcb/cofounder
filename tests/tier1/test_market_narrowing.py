"""SAM only means something inside a stated market.

The behaviour worth pinning is the refusal. With no market fact there is no
serviceable available market to report, and a run that invented one from a
global figure would be producing the deck's most misleading number on its own
initiative — which is the failure this agent already exists to prevent, moved
one level down from the TAM.
"""

import uuid
from datetime import datetime, timezone

import pytest

# The fakes come from the market-research tests rather than being rebuilt here:
# a forked fake that drifts from the real protocol keeps passing while the
# thing it stands in for is broken. pytest puts the test directory on the path,
# so this is a plain module import.
from test_market_research import FakeModel, FakeSearch, a_draft, a_result, an_agent

from founder.agents.contracts import ResearchDossier
from founder.agents.research import (
    DraftAssumption,
    DraftCitation,
    DraftGrowthRate,
    DraftMarketSize,
    DraftNarrowing,
    market_of,
    market_queries,
)
from founder.memory.inmemory import InMemoryStore
from founder.memory.records import FactKind, ProfileFact
from founder.memory.slice import MemorySlice

pytestmark = pytest.mark.tier1

NOW = datetime(2026, 8, 17, tzinfo=timezone.utc)


def _fact(kind: FactKind, value: str) -> ProfileFact:
    return ProfileFact(
        id=uuid.uuid4(),
        founder_id=uuid.uuid4(),
        kind=kind,
        value=value,
        confidence=0.9,
        source="stated_by_founder",
        observed_at=NOW,
    )


def test_a_market_fact_produces_three_queries():
    queries = market_queries("hourly sports coaching", market="Bangalore, India")

    assert len(queries) == 3


def test_the_topic_itself_is_still_asked():
    queries = market_queries("hourly sports coaching", market="India")

    assert queries[0].text == "hourly sports coaching"


def test_the_size_query_names_the_market_and_asks_for_depth():
    queries = market_queries("hourly sports coaching", market="Bangalore, India")
    sizing = next(q for q in queries if "market size" in q.text)

    assert "Bangalore, India" in sizing.text
    assert sizing.search_depth == "advanced"


def test_the_growth_query_is_bounded_to_recent_years():
    # A CAGR published in 2019 for 2019-2024 is a historical fact wearing a
    # forecast's clothes, and it is what an unbounded query returns first.
    queries = market_queries("hourly sports coaching", market="India")
    growth = next(q for q in queries if "CAGR" in q.text)

    assert growth.time_range == "year"


def test_without_a_market_there_is_only_the_topic():
    queries = market_queries("hourly sports coaching", market=None)

    assert len(queries) == 1
    assert queries[0].text == "hourly sports coaching"


def test_the_market_is_read_off_the_slice():
    memory = MemorySlice(
        profile=[
            _fact(FactKind.SKILL, "Spring Boot"),
            _fact(FactKind.MARKET, "Bangalore, India"),
        ]
    )

    assert market_of(memory) == "Bangalore, India"


def test_a_slice_with_no_market_fact_yields_none():
    memory = MemorySlice(profile=[_fact(FactKind.SKILL, "Spring Boot")])

    assert market_of(memory) is None


def test_no_slice_at_all_yields_none():
    assert market_of(None) is None


def test_narrowing_is_absent_from_a_dossier_by_default():
    assert ResearchDossier.model_fields["narrowing"].default is None


def test_the_schema_tells_the_model_not_to_narrow_without_a_market():
    from founder.agents.research import DraftDossier

    described = DraftDossier.model_fields["narrowing"].description.lower()

    assert "market" in described
    assert "global" in described


def test_the_som_assumption_is_required_of_the_draft():
    schema = DraftNarrowing.model_json_schema()

    assert "som_assumption" in schema["required"]


def _slice(*facts: ProfileFact) -> MemorySlice:
    return MemorySlice(profile=list(facts))


def _a_narrowing(growth: DraftGrowthRate | None = None) -> DraftNarrowing:
    return DraftNarrowing(
        sam=DraftMarketSize(low=1e6, high=4e6, uncertainty="nobody has measured this city"),
        som_value=80_000.0,
        som_share=0.02,
        som_assumption=DraftAssumption(
            claim="2% of the serviceable market in year one",
            rests_on="the two turfs already reachable",
            falsified_by="fewer than 40 paid bookings in the first quarter",
        ),
        growth=growth,
    )


def _run(draft, memory):
    store = InMemoryStore()
    search = FakeSearch(a_result())
    agent = an_agent(search, FakeModel(draft), store)
    return search, agent.research(
        topic="dental practice software",
        founder_id=store.ensure_founder("me"),
        memory=memory,
    )


def test_a_market_fact_makes_the_agent_ask_three_questions():
    search, _ = _run(a_draft(), _slice(_fact(FactKind.MARKET, "India")))

    assert len(search.queries) == 3


def test_no_market_fact_leaves_the_agent_asking_one():
    search, _ = _run(a_draft(), _slice(_fact(FactKind.SKILL, "Spring Boot")))

    assert len(search.queries) == 1


def test_a_drafted_narrowing_reaches_the_dossier():
    draft = a_draft()
    draft.narrowing = _a_narrowing()

    _, result = _run(draft, _slice(_fact(FactKind.MARKET, "India")))

    assert result.dossier.narrowing.som.value == 80_000.0
    assert result.dossier.narrowing.som.assumption.falsified_by.startswith("fewer than 40")


def test_a_narrowing_the_model_declined_to_make_stays_absent():
    _, result = _run(a_draft(), _slice(_fact(FactKind.SKILL, "Spring Boot")))

    assert result.dossier.narrowing is None


def test_a_growth_rate_whose_quote_is_in_the_page_survives():
    draft = a_draft()
    draft.narrowing = _a_narrowing(
        growth=DraftGrowthRate(
            cagr=0.14,
            period="2024-2030",
            citation=DraftCitation(source=1, quote="spend roughly $1,200 per year"),
        )
    )

    _, result = _run(draft, _slice(_fact(FactKind.MARKET, "India")))

    assert result.dossier.narrowing.growth.cagr == 0.14


def test_an_invented_growth_rate_is_dropped_and_the_narrowing_survives():
    # The narrowing is worth more than the CAGR. Raising would cost the SAM and
    # the SOM over a number that was only ever decoration.
    draft = a_draft()
    draft.narrowing = _a_narrowing(
        growth=DraftGrowthRate(
            cagr=0.99,
            period="2024-2030",
            citation=DraftCitation(source=1, quote="this sentence is in no page"),
        )
    )

    _, result = _run(draft, _slice(_fact(FactKind.MARKET, "India")))

    assert result.dossier.narrowing.growth is None
    assert result.dossier.narrowing.som.value == 80_000.0


def test_the_prompt_tells_the_model_the_market_it_was_given():
    store = InMemoryStore()
    model = FakeModel(a_draft())
    an_agent(FakeSearch(a_result()), model, store).research(
        topic="dental practice software",
        founder_id=store.ensure_founder("me"),
        memory=_slice(_fact(FactKind.MARKET, "Bangalore, India")),
    )

    assert "sells into: Bangalore, India" in model.calls[0]["user"]


def test_the_prompt_says_so_when_there_is_no_market():
    store = InMemoryStore()
    model = FakeModel(a_draft())
    an_agent(FakeSearch(a_result()), model, store).research(
        topic="dental practice software",
        founder_id=store.ensure_founder("me"),
        memory=_slice(_fact(FactKind.SKILL, "Spring Boot")),
    )

    assert "has not stated a market" in model.calls[0]["user"]


# The renderer. A narrowing the agent computed and the founder never sees is a
# narrowing that was not worth computing.

from founder.agents.contracts import GrowthRate, MarketNarrowing, MarketSize, Som  # noqa: E402
from founder.agents.contracts import Assumption, Citation  # noqa: E402
from founder.orchestrator.render import render_dossier  # noqa: E402


def _rendered(narrowing: MarketNarrowing | None) -> str:
    _, result = _run(a_draft(), _slice(_fact(FactKind.MARKET, "India")))
    result.dossier.narrowing = narrowing
    return render_dossier(result)


def _narrowing(growth: GrowthRate | None = None) -> MarketNarrowing:
    return MarketNarrowing(
        sam=MarketSize(low=1e6, high=4e6, uncertainty="nobody has measured this city"),
        som=Som(
            value=80_000.0,
            share_of_sam=0.02,
            assumption=Assumption(
                claim="2% of the serviceable market in year one",
                rests_on="the two turfs already reachable",
                falsified_by="fewer than 40 paid bookings in the first quarter",
            ),
        ),
        growth=growth,
    )


def test_the_sam_reaches_the_screen():
    assert "SERVICEABLE MARKET" in _rendered(_narrowing())


def test_the_som_is_shown_as_an_assumption_not_a_finding():
    # The one figure here no source supports. Printed as a bare number beside a
    # sourced SAM it would read as the same kind of thing, which it is not.
    rendered = _rendered(_narrowing())

    assert "assumed:" in rendered
    assert "fewer than 40 paid bookings" in rendered


def test_a_growth_rate_is_shown_as_a_percentage_not_a_fraction():
    rendered = _rendered(
        _narrowing(
            growth=GrowthRate(
                cagr=0.14,
                period="2024-2030",
                citation=Citation(source_id=uuid.uuid4(), quote="grew 14% a year"),
            )
        )
    )

    assert "14.0%" in rendered


def test_no_serviceable_section_when_the_agent_declined_to_narrow():
    assert "SERVICEABLE MARKET" not in _rendered(None)

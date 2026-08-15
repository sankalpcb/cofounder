import uuid

import pytest

from founder.agents.research import (
    DraftCitation,
    DraftDerivation,
    DraftDerivationInput,
    DraftDossier,
    DraftFinding,
    DraftMarketSize,
    MarketResearch,
    ResearchError,
)
from founder.agents.contracts import Direction, Strength
from founder.memory.store import InMemoryStore
from founder.tools.search import SearchResult

pytestmark = pytest.mark.tier1

CLINIC_BODY = "Dental clinics in the US spend roughly $1,200 per year on practice software."
COUNT_BODY = "There are about 200,000 dental clinics operating in the United States."


class FakeSearch:
    """Stands in for Tavily. Records queries, replays fixed results."""

    def __init__(self, *results: SearchResult):
        self._results = list(results)
        self.queries: list[str] = []

    def search(self, query: str, *, max_results: int = 5) -> list[SearchResult]:
        self.queries.append(query)
        return self._results


class FakeModel:
    """Stands in for ModelClient. Returns a scripted draft, records the prompt."""

    def __init__(self, draft: DraftDossier):
        self._draft = draft
        self.calls: list[dict] = []

    def structured(self, **kwargs):
        self.calls.append(kwargs)
        return self._draft


def a_result(url: str = "https://example.com/a", body: str = CLINIC_BODY) -> SearchResult:
    return SearchResult(url=url, title="Dental IT spend", body=body)


def a_draft(
    *,
    findings: list[DraftFinding] | None = None,
    market_size: DraftMarketSize | None = None,
) -> DraftDossier:
    return DraftDossier(
        findings=findings
        if findings is not None
        else [
            DraftFinding(
                claim="clinics spend about $1,200 a year",
                citations=[DraftCitation(source=1, quote="spend roughly $1,200 per year")],
                direction=Direction.NEUTRAL,
                strength=Strength.SIGNAL,
            )
        ],
        market_size=market_size or DraftMarketSize(low=1e8, high=4e8, uncertainty="no public spend data"),
        incumbents=["Dentrix"],
        why_now="cloud migration",
        risks=["incumbent lock-in"],
        confidence=0.6,
    )


def an_agent(search: FakeSearch, model: FakeModel, store: InMemoryStore | None = None) -> MarketResearch:
    return MarketResearch(search=search, model=model, store=store or InMemoryStore())


def test_a_draft_market_size_without_an_uncertainty_statement_is_rejected():
    # Enforcing this with a validator alone failed against a real model: the
    # JSON schema sent to the provider showed uncertainty as optional, so the
    # provider had no reason to fill it and the run died on the retry. Making
    # the field required puts the rule where the model can actually see it.
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        DraftMarketSize(low=1e8, high=4e8)


def test_the_schema_sent_to_the_model_marks_uncertainty_as_required():
    schema = DraftDossier.model_json_schema()["$defs"]["DraftMarketSize"]

    assert "uncertainty" in schema["required"]


def test_the_schema_tells_the_model_that_money_is_absolute_not_abbreviated():
    # A real run returned low=1.82 meaning "1.82 billion", which rendered as
    # $1.8K — a TAM wrong by a factor of a billion, which is precisely the
    # failure this agent exists to prevent. Sources quote figures as "1.82B",
    # so the schema has to say which form it wants.
    schema = DraftDossier.model_json_schema()["$defs"]["DraftMarketSize"]

    for field in ("low", "high"):
        assert "absolute" in schema["properties"][field]["description"].lower()


def test_derivation_inputs_are_told_the_same_thing():
    schema = DraftDossier.model_json_schema()["$defs"]["DraftDerivationInput"]

    assert "absolute" in schema["properties"]["value"]["description"].lower()


def test_a_derivations_residual_uncertainty_reaches_the_dossier():
    # A sourced calculation still rests on assumptions. Carrying the caveat
    # through means the founder sees it next to the number.
    store = InMemoryStore()
    founder = store.ensure_founder("f")
    search = FakeSearch(a_result())
    draft = a_draft(
        market_size=DraftMarketSize(
            uncertainty="assumes every clinic buys software",
            derivation=DraftDerivation(
                inputs=[
                    DraftDerivationInput(
                        name="annual spend",
                        value=1_200.0,
                        citation=DraftCitation(source=1, quote="spend roughly $1,200 per year"),
                    )
                ],
                formula="annual_spend",
                result=1_200.0,
            ),
        )
    )

    result = an_agent(search, FakeModel(draft), store).research(topic="t", founder_id=founder)

    assert result.dossier.market_size.uncertainty == "assumes every clinic buys software"


def test_the_topic_is_searched_for():
    search = FakeSearch(a_result())

    an_agent(search, FakeModel(a_draft())).research(topic="dental software", founder_id=uuid.uuid4())

    assert "dental software" in search.queries[0]


def test_every_search_result_is_cached_as_a_source():
    # A citation can only be checked against text the system kept. Caching at
    # research time is what makes tier-3 a string comparison later.
    store = InMemoryStore()
    founder = store.ensure_founder("f")
    search = FakeSearch(a_result(), a_result(url="https://example.com/b", body=COUNT_BODY))

    result = an_agent(search, FakeModel(a_draft()), store).research(topic="t", founder_id=founder)

    assert len(result.dossier.sources) == 2
    assert set(store.bodies([s.id for s in result.dossier.sources]).values()) == {CLINIC_BODY, COUNT_BODY}


def test_a_citation_index_becomes_the_real_source_id():
    # The model never sees or writes a uuid. It cites source 1, and the agent
    # resolves that to a stored id, so a fabricated identifier is not an
    # available failure — the model has no way to spell one.
    store = InMemoryStore()
    founder = store.ensure_founder("f")
    search = FakeSearch(a_result())

    result = an_agent(search, FakeModel(a_draft()), store).research(topic="t", founder_id=founder)

    cited = result.dossier.findings[0].citations[0].source_id
    assert cited == result.dossier.sources[0].id


def test_a_citation_pointing_past_the_last_source_is_rejected():
    search = FakeSearch(a_result())
    draft = a_draft(
        findings=[
            DraftFinding(
                claim="x",
                citations=[DraftCitation(source=7, quote="spend roughly $1,200 per year")],
                direction=Direction.NEUTRAL,
                strength=Strength.SIGNAL,
            )
        ]
    )

    with pytest.raises(ResearchError, match="source 7"):
        an_agent(search, FakeModel(draft)).research(topic="t", founder_id=uuid.uuid4())


def test_a_finding_whose_quote_is_not_in_its_source_is_discarded():
    # The named failure mode for this agent is confident invention. A claim
    # whose supporting text is not in the page never reaches the founder.
    search = FakeSearch(a_result())
    draft = a_draft(
        findings=[
            DraftFinding(
                claim="clinics spend $9,000 a year",
                citations=[DraftCitation(source=1, quote="spend $9,000 per year")],
                direction=Direction.SUPPORTS,
                strength=Strength.SIGNAL,
            )
        ]
    )

    result = an_agent(search, FakeModel(draft)).research(topic="t", founder_id=uuid.uuid4())

    assert result.dossier.findings == []
    assert [f.claim for f in result.discarded] == ["clinics spend $9,000 a year"]


def test_a_finding_keeps_its_grounded_citation_when_another_is_unsupported():
    search = FakeSearch(a_result())
    draft = a_draft(
        findings=[
            DraftFinding(
                claim="clinics spend about $1,200 a year",
                citations=[
                    DraftCitation(source=1, quote="spend roughly $1,200 per year"),
                    DraftCitation(source=1, quote="and rising 40% annually"),
                ],
                direction=Direction.NEUTRAL,
                strength=Strength.SIGNAL,
            )
        ]
    )

    result = an_agent(search, FakeModel(draft)).research(topic="t", founder_id=uuid.uuid4())

    quotes = [c.quote for c in result.dossier.findings[0].citations]
    assert quotes == ["spend roughly $1,200 per year"]
    assert result.discarded == []


def test_a_grounded_finding_survives():
    search = FakeSearch(a_result())

    result = an_agent(search, FakeModel(a_draft())).research(topic="t", founder_id=uuid.uuid4())

    assert [f.claim for f in result.dossier.findings] == ["clinics spend about $1,200 a year"]


def test_research_with_no_search_results_refuses_before_calling_the_model():
    # Nothing found means nothing citable. Asking the model anyway invites it
    # to answer from memory, which is exactly the output to prevent.
    model = FakeModel(a_draft())

    with pytest.raises(ResearchError, match="no sources"):
        an_agent(FakeSearch(), model).research(topic="t", founder_id=uuid.uuid4())

    assert model.calls == []


def test_the_prompt_carries_each_source_index_and_its_text():
    search = FakeSearch(a_result())
    model = FakeModel(a_draft())

    an_agent(search, model).research(topic="t", founder_id=uuid.uuid4())

    prompt = model.calls[0]["user"]
    assert "[1]" in prompt
    assert CLINIC_BODY in prompt


def test_a_derivation_input_citation_is_resolved_and_checked_too():
    # A sourced derivation is the alternative to a bare TAM. Its inputs are
    # claims like any other and get the same grounding treatment.
    store = InMemoryStore()
    founder = store.ensure_founder("f")
    search = FakeSearch(a_result(), a_result(url="https://example.com/b", body=COUNT_BODY))
    draft = a_draft(
        market_size=DraftMarketSize(
            uncertainty="assumes every clinic buys software",
            derivation=DraftDerivation(
                inputs=[
                    DraftDerivationInput(
                        name="clinics",
                        value=200_000.0,
                        citation=DraftCitation(source=2, quote="about 200,000 dental clinics"),
                    ),
                    DraftDerivationInput(
                        name="annual spend",
                        value=1_200.0,
                        citation=DraftCitation(source=1, quote="spend roughly $1,200 per year"),
                    ),
                ],
                formula="clinics * annual_spend",
                result=240_000_000.0,
            )
        )
    )

    result = an_agent(search, FakeModel(draft), store).research(topic="t", founder_id=founder)

    derivation = result.dossier.market_size.derivation
    assert derivation.inputs[0].citation.source_id == result.dossier.sources[1].id
    assert not result.dossier.market_size.is_estimate_only


def test_a_derivation_resting_on_an_unsupported_input_is_rejected():
    # Silently downgrading to a range would hide that the model invented a
    # number; the run fails instead.
    search = FakeSearch(a_result())
    draft = a_draft(
        market_size=DraftMarketSize(
            uncertainty="assumes every clinic buys software",
            derivation=DraftDerivation(
                inputs=[
                    DraftDerivationInput(
                        name="clinics",
                        value=200_000.0,
                        citation=DraftCitation(source=1, quote="there are 500,000 clinics"),
                    )
                ],
                formula="clinics",
                result=200_000.0,
            )
        )
    )

    with pytest.raises(ResearchError, match="not supported"):
        an_agent(search, FakeModel(draft)).research(topic="t", founder_id=uuid.uuid4())


def test_the_arithmetic_is_recomputed_rather_than_trusted():
    # Section 4.2: the arithmetic executes in code, not in the model. A result
    # that does not follow from the inputs is corrected, not reported.
    store = InMemoryStore()
    founder = store.ensure_founder("f")
    search = FakeSearch(a_result(), a_result(url="https://example.com/b", body=COUNT_BODY))
    draft = a_draft(
        market_size=DraftMarketSize(
            uncertainty="assumes every clinic buys software",
            derivation=DraftDerivation(
                inputs=[
                    DraftDerivationInput(
                        name="clinics",
                        value=200_000.0,
                        citation=DraftCitation(source=2, quote="about 200,000 dental clinics"),
                    ),
                    DraftDerivationInput(
                        name="annual_spend",
                        value=1_200.0,
                        citation=DraftCitation(source=1, quote="spend roughly $1,200 per year"),
                    ),
                ],
                formula="clinics * annual_spend",
                result=999_999.0,
            )
        )
    )

    result = an_agent(search, FakeModel(draft), store).research(topic="t", founder_id=founder)

    assert result.dossier.market_size.derivation.result == 240_000_000.0


def derivation_with_formula(formula: str) -> DraftMarketSize:
    return DraftMarketSize(
        uncertainty="assumes every clinic buys software",
        derivation=DraftDerivation(
            inputs=[
                DraftDerivationInput(
                    name="clinics",
                    value=200_000.0,
                    citation=DraftCitation(source=1, quote="spend roughly $1,200 per year"),
                )
            ],
            formula=formula,
            result=200_000.0,
        )
    )


def test_a_formula_referring_to_an_input_that_does_not_exist_is_rejected():
    # An unverifiable formula is worth no more than an unsourced number.
    search = FakeSearch(a_result())
    draft = a_draft(market_size=derivation_with_formula("clinics * churn_rate"))

    with pytest.raises(ResearchError, match="churn_rate"):
        an_agent(search, FakeModel(draft)).research(topic="t", founder_id=uuid.uuid4())


def test_a_formula_that_is_not_plain_arithmetic_is_rejected():
    # The formula is evaluated, so it is treated as untrusted input: numbers
    # and operators only, never arbitrary code.
    search = FakeSearch(a_result())
    draft = a_draft(market_size=derivation_with_formula("__import__('os').getcwd()"))

    with pytest.raises(ResearchError):
        an_agent(search, FakeModel(draft)).research(topic="t", founder_id=uuid.uuid4())


def test_input_names_with_spaces_are_usable_in_the_formula():
    store = InMemoryStore()
    founder = store.ensure_founder("f")
    search = FakeSearch(a_result())
    draft = a_draft(
        market_size=DraftMarketSize(
            uncertainty="assumes every clinic buys software",
            derivation=DraftDerivation(
                inputs=[
                    DraftDerivationInput(
                        name="annual spend",
                        value=1_200.0,
                        citation=DraftCitation(source=1, quote="spend roughly $1,200 per year"),
                    )
                ],
                formula="annual_spend * 2",
                result=0.0,
            )
        )
    )

    result = an_agent(search, FakeModel(draft), store).research(topic="t", founder_id=founder)

    assert result.dossier.market_size.derivation.result == 2_400.0


def test_the_dossier_reports_the_model_confidence_and_open_questions():
    search = FakeSearch(a_result())

    result = an_agent(search, FakeModel(a_draft())).research(topic="t", founder_id=uuid.uuid4())

    assert result.dossier.confidence == 0.6
    assert result.dossier.why_now == "cloud migration"

import uuid

import pytest
from pydantic import ValidationError

from founder.agents.research import (
    DraftCitation,
    DraftDerivation,
    DraftDerivationInput,
    DraftDossier,
    DraftFinding,
    DraftMarketSize,
    MarketResearch,
    ResearchError,
    evaluate,
)
from founder.agents.contracts import Direction, Strength
from founder.agents.sourcing import Extract
from founder.memory.store import InMemoryStore
from founder.models import Tier
from founder.tools.search import SearchResult

pytestmark = pytest.mark.tier1

CLINIC_BODY = "Dental clinics in the US spend roughly $1,200 per year on practice software."
COUNT_BODY = "There are about 200,000 dental clinics operating in the United States."


class FakeSearch:
    """Stands in for Tavily. Records queries, replays fixed results.

    Takes the parameters ``Query`` can carry as well as the query itself: a
    fake that accepted less than the real protocol would fail a sized or
    recency-bounded search while the tool it stands in for handles it, which
    makes the fake the thing under test.
    """

    def __init__(self, *results: SearchResult):
        self._results = list(results)
        self.queries: list[str] = []
        #: Every call as it was made, parameters included, for tests about how
        #: a question was asked rather than only about what was asked.
        self.calls: list[dict] = []

    def search(self, query: str, *, max_results: int = 5, **params) -> list[SearchResult]:
        self.queries.append(query)
        self.calls.append({"query": query, "max_results": max_results, **params})
        return self._results


class FakeModel:
    """Stands in for ModelClient. Returns a scripted draft, records the prompt.

    Two models are being stood in for, because the agent uses two tiers: the
    cheap one that reads each page and the strong one that interprets what it
    kept. ``calls`` holds the synthesis calls, so tests written before the
    split still read the way they did.

    A test that says nothing about mining gets a miner that keeps the whole
    page, which is what the agent saw before the split existed. Tests about
    the split script ``extracts`` instead.
    """

    def __init__(self, draft: DraftDossier, *, extracts: list[Extract] | None = None):
        self._draft = draft
        self._extracts = list(extracts) if extracts is not None else None
        self.calls: list[dict] = []
        self.mining_calls: list[dict] = []

    def structured(self, **kwargs):
        if kwargs.get("schema") is Extract:
            self.mining_calls.append(kwargs)
            if self._extracts is not None:
                return self._extracts[len(self.mining_calls) - 1]
            return Extract(passages=[_page_under_test(kwargs["user"])])
        self.calls.append(kwargs)
        return self._draft


def _page_under_test(mining_prompt: str) -> str:
    """The page body out of a mining prompt: question, header, then the page."""
    return mining_prompt.split("\n\n", 2)[2]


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


BOILERPLATE = "Accept all cookies to continue browsing this site."


def test_the_pages_are_read_on_the_cheap_tier_and_interpreted_on_the_strong_one():
    # Spec section 5. Reading forty pages is bulk work; deciding what they add
    # up to is not. The split is what keeps a run affordable enough to do daily.
    search = FakeSearch(a_result())
    model = FakeModel(a_draft())

    an_agent(search, model).research(topic="t", founder_id=uuid.uuid4())

    assert [call["tier"] for call in model.mining_calls] == [Tier.CHEAP]
    assert [call["tier"] for call in model.calls] == [Tier.STRONG]


def test_the_strong_model_is_shown_what_was_mined_rather_than_the_whole_page():
    search = FakeSearch(a_result(body=f"{BOILERPLATE} {CLINIC_BODY}"))
    model = FakeModel(a_draft(), extracts=[Extract(passages=[CLINIC_BODY])])

    an_agent(search, model).research(topic="t", founder_id=uuid.uuid4())

    prompt = model.calls[0]["user"]
    assert CLINIC_BODY in prompt
    assert BOILERPLATE not in prompt


def test_a_quote_from_a_mined_passage_is_still_checked_against_the_full_page():
    # The invariant that makes the split safe: the strong model reads an
    # extract, but its quotes are verified against the page as fetched. Mining
    # can lose text; it can never launder a quote into one.
    store = InMemoryStore()
    founder = store.ensure_founder("f")
    search = FakeSearch(a_result(body=f"{BOILERPLATE} {CLINIC_BODY}"))
    model = FakeModel(a_draft(), extracts=[Extract(passages=[CLINIC_BODY])])

    result = an_agent(search, model, store).research(topic="t", founder_id=founder)

    assert [f.claim for f in result.dossier.findings] == ["clinics spend about $1,200 a year"]
    assert result.discarded == []


def test_how_much_the_mining_pass_saved_is_reported():
    # Spec section 5 expects the split to move most token volume to the cheap
    # tier, and calls that a forecast rather than a measurement. It stops being
    # a forecast when the run says what it dropped.
    search = FakeSearch(a_result(body=f"{BOILERPLATE} {CLINIC_BODY}"))
    model = FakeModel(a_draft(), extracts=[Extract(passages=[CLINIC_BODY])])

    result = an_agent(search, model).research(topic="t", founder_id=uuid.uuid4())

    assert result.mining.share_kept < 1.0
    assert result.mining.read == len(f"{BOILERPLATE} {CLINIC_BODY}")


def test_a_page_the_miner_found_nothing_in_is_left_out_of_the_synthesis():
    search = FakeSearch(a_result(), a_result(url="https://example.com/b", body=COUNT_BODY))
    model = FakeModel(a_draft(), extracts=[Extract(passages=[CLINIC_BODY]), Extract(passages=[])])

    an_agent(search, model).research(topic="t", founder_id=uuid.uuid4())

    assert COUNT_BODY not in model.calls[0]["user"]


def test_the_source_list_still_numbers_every_page_the_run_fetched():
    # A page mined to nothing is still a page this run read, and dropping it
    # from the numbering would shift every index below it — turning citation
    # by index, the mechanism that makes fabrication inexpressible, into a
    # mechanism that silently mis-attributes.
    store = InMemoryStore()
    founder = store.ensure_founder("f")
    search = FakeSearch(a_result(url="https://example.com/skipped", body=COUNT_BODY), a_result())
    model = FakeModel(a_draft(), extracts=[Extract(passages=[]), Extract(passages=[CLINIC_BODY])])

    result = an_agent(search, model, store).research(topic="t", founder_id=founder)

    assert [s.url for s in result.dossier.sources] == [
        "https://example.com/skipped",
        "https://example.com/a",
    ]
    assert "[2]" in model.calls[0]["user"]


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


def test_a_finding_citing_a_source_past_the_last_one_costs_that_finding_only():
    # This used to fail the whole run. The live tier-5 suite showed what that
    # costs: one out-of-range integer from the model threw away an entire
    # report. The claim is dropped and named; the rest of the dossier stands.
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

    result = an_agent(search, FakeModel(draft)).research(topic="t", founder_id=uuid.uuid4())

    assert result.dossier.findings == []
    assert result.fabricated == ["x"]


def test_a_market_size_input_citing_a_source_that_does_not_exist_still_fails_the_run():
    # The forgiveness stops here. A dossier missing one claim is still a
    # dossier; a market size resting on a page nobody fetched is the failure
    # this agent exists to prevent, and there is nothing honest to degrade to.
    search = FakeSearch(a_result())
    draft = a_draft(
        market_size=DraftMarketSize(
            uncertainty="assumes every clinic buys software",
            derivation=DraftDerivation(
                inputs=[
                    DraftDerivationInput(
                        name="annual spend",
                        value=1_200.0,
                        citation=DraftCitation(source=7, quote="spend roughly $1,200 per year"),
                    )
                ],
                formula="annual_spend",
                result=1_200.0,
            ),
        )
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
    # and operators only, never arbitrary code. Refused at both layers: the
    # schema so the model is told and can correct it, and the evaluator so the
    # guarantee does not depend on which path built the derivation.
    with pytest.raises(ValidationError):
        derivation_with_formula("__import__('os').getcwd()")

    with pytest.raises(ResearchError):
        evaluate("__import__('os').getcwd()", {})


def test_prose_in_the_formula_field_is_a_schema_violation_not_a_dead_run():
    # The live failure this comes from: the model refused to derive a figure
    # the sources did not support — the right call — and said so in the formula
    # field, which is the one field that is executed rather than read. Saying
    # it harder in the description was the previous answer and the same reply
    # came back. A ValidationError is quoted to the model and retried; a
    # ResearchError raised after assembly ends the run with nothing to show.
    with pytest.raises(ValidationError, match="arithmetic"):
        derivation_with_formula(
            "No derivation - sources publish no aggregate market size, number of "
            "coaches, hours billed, or total spend figures to derive TAM"
        )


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


def test_the_schema_tells_the_model_when_to_leave_the_derivation_out():
    # A live tier-5 run had the model do exactly the right thing — refuse to
    # derive a figure the sources do not support — and express it by writing
    # "No derivation possible" into the formula field, which killed the run.
    # The field was labelled "preferred", so filling it looked like the better
    # answer even when it was the impossible one. A rule the model cannot see
    # is a rule it will not follow, and neither is a rule it cannot obey.
    schema = DraftDossier.model_json_schema()["$defs"]["DraftMarketSize"]

    description = schema["properties"]["derivation"]["description"].lower()
    assert "null" in description
    assert "low" in description and "high" in description


def test_the_formula_field_says_it_takes_arithmetic_and_nothing_else():
    schema = DraftDossier.model_json_schema()["$defs"]["DraftDerivation"]

    description = schema["properties"]["formula"]["description"].lower()
    assert "sentence" in description or "prose" in description or "explanation" in description

import uuid
from datetime import datetime, timezone

import pytest

from founder.agents.contracts import (
    Citation,
    Derivation,
    DerivationInput,
    Finding,
    MarketSize,
    ResearchDossier,
    Source,
)
from founder.agents.research import ResearchResult
from founder.agents.sourcing import Mining
from founder.orchestrator.render import humanise_money, render_competitor_map, render_dossier

pytestmark = pytest.mark.tier1

SOURCE_ONE = Source(id=uuid.uuid4(), url="https://example.com/a", fetched_at=datetime.now(timezone.utc))
SOURCE_TWO = Source(id=uuid.uuid4(), url="https://example.com/b", fetched_at=datetime.now(timezone.utc))


def a_finding(claim: str = "clinics spend about $1,200 a year", source: Source = SOURCE_ONE) -> Finding:
    return Finding(claim=claim, citations=[Citation(source_id=source.id, quote="spend roughly $1,200")])


def a_dossier(**overrides) -> ResearchDossier:
    fields = {
        "findings": [a_finding()],
        "sources": [SOURCE_ONE, SOURCE_TWO],
        "confidence": 0.6,
        "market_size": MarketSize(low=1e8, high=4e8, uncertainty="no public spend data"),
        "incumbents": ["Dentrix"],
        "why_now": "cloud migration",
        "risks": ["incumbent lock-in"],
    }
    fields.update(overrides)
    return ResearchDossier(**fields)


def a_derivation() -> Derivation:
    return Derivation(
        inputs=[
            DerivationInput(
                name="clinics",
                value=200_000.0,
                citation=Citation(source_id=SOURCE_ONE.id, quote="about 200,000 clinics"),
            )
        ],
        formula="clinics * 1200",
        result=240_000_000.0,
    )


def test_every_claim_appears():
    out = render_dossier(ResearchResult(dossier=a_dossier()))

    assert "clinics spend about $1,200 a year" in out


def test_a_claim_is_shown_with_the_source_it_rests_on():
    # A claim printed without its source is indistinguishable from an
    # unsourced one, which defeats the point of the whole pipeline.
    out = render_dossier(ResearchResult(dossier=a_dossier()))

    assert "[1]" in out
    assert "https://example.com/a" in out


def test_source_numbers_in_claims_match_the_source_list():
    dossier = a_dossier(findings=[a_finding(source=SOURCE_TWO)])

    out = render_dossier(ResearchResult(dossier=dossier))

    claim_line = next(line for line in out.splitlines() if "clinics spend" in line)
    assert "[2]" in claim_line


def test_a_range_is_shown_with_its_uncertainty():
    out = render_dossier(ResearchResult(dossier=a_dossier()))

    assert "no public spend data" in out
    assert "$100.0M" in out and "$400.0M" in out


def test_a_derivation_shows_its_formula_and_result():
    # The founder can only check arithmetic that is shown to them.
    dossier = a_dossier(market_size=MarketSize(derivation=a_derivation()))

    out = render_dossier(ResearchResult(dossier=dossier))

    assert "clinics * 1200" in out
    assert "$240.0M" in out


def test_discarded_claims_are_reported_rather_than_hidden():
    # How much a run had to throw away is the clearest signal of source
    # quality; hiding it would make a bad run look like a good one.
    result = ResearchResult(dossier=a_dossier(), discarded=[a_finding(claim="clinics spend $9,000")])

    out = render_dossier(result)

    assert "discarded" in out.lower()
    assert "clinics spend $9,000" in out


def test_a_clean_run_says_nothing_about_discards():
    out = render_dossier(ResearchResult(dossier=a_dossier()))

    assert "discarded" not in out.lower()


def test_incumbents_risks_and_why_now_are_shown():
    out = render_dossier(ResearchResult(dossier=a_dossier()))

    assert "Dentrix" in out
    assert "cloud migration" in out
    assert "incumbent lock-in" in out


def test_open_questions_are_shown_when_present():
    out = render_dossier(ResearchResult(dossier=a_dossier(open_questions=["no data on churn"])))

    assert "no data on churn" in out


def test_a_dossier_with_no_findings_says_so_explicitly():
    # An empty findings list rendered as a blank section reads like a clean
    # run. It is the opposite.
    out = render_dossier(ResearchResult(dossier=a_dossier(findings=[])))

    assert "no supported claims" in out.lower()


def test_money_is_abbreviated_by_magnitude():
    assert humanise_money(240_000_000) == "$240.0M"
    assert humanise_money(2_400_000_000) == "$2.4B"
    assert humanise_money(24_000) == "$24.0K"
    assert humanise_money(240) == "$240"


def test_a_source_quoted_twice_is_referenced_once():
    # A claim backed by two passages from one page is not a claim backed by
    # two sources, and "[1] [1]" is exactly how it would read.
    source = Source(id=uuid.uuid4(), url="https://example.com/a", fetched_at=datetime.now())
    dossier = ResearchDossier(
        findings=[
            Finding(
                claim="clinics spend about $1,200 a year",
                citations=[
                    Citation(source_id=source.id, quote="spend roughly $1,200"),
                    Citation(source_id=source.id, quote="and rising 40% annually"),
                ],
            )
        ],
        sources=[source],
        confidence=0.6,
        market_size=MarketSize(low=1e8, high=4e8, uncertainty="no public data"),
        incumbents=[],
        why_now="cloud migration",
        risks=[],
    )

    rendered = render_dossier(ResearchResult(dossier=dossier))

    assert "[1] [1]" not in rendered
    assert "clinics spend about $1,200 a year [1]" in rendered


def test_the_reading_pass_reports_what_it_read_and_what_it_kept():
    # Spec section 8 puts "cost surfaced in CLI output" against cost drift, and
    # section 5 calls the cheap/strong saving a forecast rather than a
    # measurement. This line is where it stops being a forecast.
    result = ResearchResult(
        dossier=a_dossier(),
        mining=Mining(reading={SOURCE_ONE.id: "kept"}, skipped=[SOURCE_TWO.id], read=1000, kept=250),
    )

    assert "read 2 pages, kept 25%" in render_dossier(result)


def test_a_page_the_reading_pass_could_not_quote_is_named_as_kept_in_full():
    # A run quietly falling back on every page has lost the saving entirely,
    # and looks identical in every other respect to one that worked.
    result = ResearchResult(
        dossier=a_dossier(),
        mining=Mining(
            reading={SOURCE_ONE.id: "a", SOURCE_TWO.id: "b"},
            fell_back=[SOURCE_TWO.id],
            read=1000,
            kept=900,
        ),
    )

    assert "1 kept in full" in render_dossier(result)


def test_a_run_that_did_no_reading_pass_says_nothing_about_it():
    assert "kept" not in render_dossier(ResearchResult(dossier=a_dossier()))


def test_the_competitor_map_reports_its_reading_pass_too():
    from founder.agents.competitor import CompetitorResult
    from founder.agents.contracts import CompetitorMap

    result = CompetitorResult(
        map=CompetitorMap(
            findings=[],
            sources=[SOURCE_ONE],
            confidence=0.5,
            competitors=[],
            graveyard=[],
            pricing_bands=[],
            positioning_gaps=[],
            moat_assessment="nothing obvious",
        ),
        mining=Mining(reading={SOURCE_ONE.id: "kept"}, read=1000, kept=300),
    )

    assert "read 1 pages, kept 30%" in render_competitor_map(result)


def test_a_claim_that_cited_a_source_nobody_fetched_is_named():
    # Silently dropping it would leave the founder reading a short dossier
    # with no way to know it had been short-changed, which is the same
    # complaint that made discards visible in the first place.
    result = ResearchResult(dossier=a_dossier(), fabricated=["clinics are switching en masse"])

    rendered = render_dossier(result)

    assert "clinics are switching en masse" in rendered
    assert "does not exist" in rendered


# --------------------------------------------------------------------------
# Signal Scout. Most weeks this renders nothing, so most of what matters here
# is how it says nothing.
# --------------------------------------------------------------------------


def a_digest(*signals) -> "SignalDigest":
    from founder.agents.contracts import SignalDigest

    return SignalDigest(
        findings=[], sources=[SOURCE_ONE], confidence=0.6, signals=list(signals)
    )


def a_surfaced_signal() -> "SurfacedSignal":
    from founder.agents.contracts import FoundersEdge, SignalKind, SurfacedSignal

    return SurfacedSignal(
        kind=SignalKind.REGULATORY,
        summary="the board will require electronic sedation filings from January",
        why_now="the rule takes effect in ninety days",
        why_you=FoundersEdge(
            fact_id=uuid.uuid4(),
            fact_value="built sedation record software",
            why="they have already shipped the filing this mandates",
        ),
        citation=Citation(source_id=SOURCE_ONE.id, quote="requires electronic filing"),
        fit_score=0.9,
    )


def a_scheduled_result(digest, *, detected=(), scanned=12, remaining=3):
    from founder.agents.scout import ScoutResult
    from founder.memory.slice import MemorySlice
    from founder.orchestrator.scheduled import ScheduledResult

    return ScheduledResult(
        result=ScoutResult(digest=digest, detected=list(detected), scanned=scanned),
        memory=MemorySlice(),
        remaining=remaining,
        stored=len(detected),
    )


def test_a_surfaced_signal_prints_the_founder_fact_it_rests_on():
    from founder.orchestrator.render import render_digest

    output = render_digest(a_scheduled_result(a_digest(a_surfaced_signal())))

    assert "built sedation record software" in output
    assert "[1]" in output


def test_a_quiet_week_reports_what_it_read_rather_than_printing_nothing():
    # A silent week is a correct outcome, but silence that looks like a crash
    # gets the feature turned off just as fast as noise does.
    from founder.agents.scout import Detected
    from founder.agents.contracts import SignalKind
    from founder.orchestrator.render import render_digest

    buried = Detected(
        kind=SignalKind.COST_CURVE,
        summary="a bakery chain raised sausage roll prices by 5p",
        content_hash="abc",
        fit_score=0.1,
        suppressed_because="fit 0.10 is below the 0.60 bar",
    )

    output = render_digest(a_scheduled_result(a_digest(), detected=[buried], scanned=12))

    assert "12" in output
    assert "sausage roll" in output
    assert "below the 0.60 bar" in output


def test_a_map_whose_entries_were_all_dropped_is_not_blamed_on_the_search():
    # The live failure: the model was handed a page naming three companies and
    # returned two that were not on it. Both were dropped, the map came out
    # empty, and the founder was told to broaden the search — advice that
    # cannot help, because the search had already returned the right page.
    from founder.agents.competitor import CompetitorResult
    from founder.agents.contracts import CompetitorMap
    from founder.orchestrator.render import render_competitor_map

    result = CompetitorResult(
        map=CompetitorMap(
            findings=[],
            sources=[SOURCE_ONE],
            confidence=0.5,
            competitors=[],
            graveyard=[],
            moat_assessment="nothing obvious",
        ),
        dropped_entries=["Transit", "Acme Corp"],
    )

    output = render_competitor_map(result)

    # Still the loudest thing on screen. An empty map quietly rendered as an
    # empty map is the "open field" reading, which is the most expensive wrong
    # conclusion here — dropping the banner would be a worse bug than pointing
    # it at the wrong culprit.
    banner = output.splitlines()[0]
    assert "MISREAD" in banner
    assert "--broaden" not in output
    assert "Transit" in output

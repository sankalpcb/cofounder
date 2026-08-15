import uuid
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from founder.agents.contracts import (
    Citation,
    Finding,
    MarketSize,
    ResearchDossier,
    Source,
    SpecialistReport,
)

pytestmark = pytest.mark.tier1


def a_source() -> Source:
    return Source(
        id=uuid.uuid4(),
        url="https://example.com/report",
        fetched_at=datetime.now(timezone.utc),
    )


def finding_citing(source: Source) -> Finding:
    return Finding(
        claim="the market grew 20%",
        citations=[Citation(source_id=source.id, quote="grew 20% in 2025")],
    )


def test_a_report_citing_a_source_it_does_not_carry_is_rejected():
    # A dangling citation is a fabricated citation as far as the reader is
    # concerned. Catching it here means tier-3 never has to guess.
    source = a_source()
    stray = Citation(source_id=uuid.uuid4(), quote="invented")

    with pytest.raises(ValidationError, match="not in the report's sources"):
        SpecialistReport(
            findings=[Finding(claim="something", citations=[stray])],
            sources=[source],
            confidence=0.8,
        )


def test_a_report_whose_citations_all_resolve_is_accepted():
    source = a_source()

    report = SpecialistReport(
        findings=[finding_citing(source)],
        sources=[source],
        confidence=0.8,
    )

    assert report.findings[0].citations[0].source_id == source.id


def test_confidence_outside_zero_to_one_is_rejected():
    with pytest.raises(ValidationError):
        SpecialistReport(findings=[], sources=[], confidence=1.5)


def test_open_questions_default_to_empty():
    assert SpecialistReport(findings=[], sources=[], confidence=0.5).open_questions == []


def test_a_research_dossier_requires_a_market_size():
    source = a_source()

    with pytest.raises(ValidationError):
        ResearchDossier(
            findings=[finding_citing(source)],
            sources=[source],
            confidence=0.7,
            incumbents=["Acme"],
            why_now="costs fell",
            risks=["regulatory"],
        )


def test_a_complete_research_dossier_is_accepted():
    source = a_source()

    dossier = ResearchDossier(
        findings=[finding_citing(source)],
        sources=[source],
        confidence=0.7,
        market_size=MarketSize(low=1e8, high=4e8, uncertainty="no public spend data"),
        incumbents=["Acme"],
        why_now="costs fell 10x",
        risks=["regulatory"],
    )

    assert dossier.market_size.is_estimate_only

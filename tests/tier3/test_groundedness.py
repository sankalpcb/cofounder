import uuid
from datetime import datetime, timezone

import pytest

from founder.agents.contracts import Citation, Finding, Source, SpecialistReport
from founder.agents.groundedness import quote_is_supported, ungrounded_citations

pytestmark = pytest.mark.tier3

BODY = "Dental clinics in the US spend roughly $1,200 per year on practice software."


def test_a_quote_appearing_verbatim_is_supported():
    assert quote_is_supported("spend roughly $1,200 per year", BODY)


def test_a_quote_differing_only_in_whitespace_is_supported():
    # Models reflow text when quoting; that is not fabrication.
    assert quote_is_supported("spend   roughly\n$1,200  per year", BODY)


def test_a_quote_differing_only_in_case_is_supported():
    assert quote_is_supported("DENTAL CLINICS IN THE US", BODY)


def test_a_quote_absent_from_the_body_is_not_supported():
    assert not quote_is_supported("clinics spend $9,000 per year", BODY)


def test_a_quote_is_not_supported_by_an_empty_body():
    assert not quote_is_supported("anything at all", "")


def a_report(quote: str, source_id: uuid.UUID) -> SpecialistReport:
    return SpecialistReport(
        findings=[Finding(claim="clinics spend money", citations=[Citation(source_id=source_id, quote=quote)])],
        sources=[Source(id=source_id, url="https://example.com/a", fetched_at=datetime.now(timezone.utc))],
        confidence=0.8,
    )


def test_a_report_whose_quotes_appear_in_their_sources_has_no_ungrounded_citations():
    source_id = uuid.uuid4()
    report = a_report("spend roughly $1,200 per year", source_id)

    assert ungrounded_citations(report, {source_id: BODY}) == []


def test_a_fabricated_quote_is_reported_as_ungrounded():
    source_id = uuid.uuid4()
    report = a_report("clinics spend $9,000 per year", source_id)

    ungrounded = ungrounded_citations(report, {source_id: BODY})

    assert [c.quote for c in ungrounded] == ["clinics spend $9,000 per year"]


def test_a_citation_whose_source_body_is_unavailable_counts_as_ungrounded():
    # Unverifiable is not the same as false, but it must not pass silently:
    # an unchecked citation is exactly what this tier exists to catch.
    source_id = uuid.uuid4()
    report = a_report("spend roughly $1,200 per year", source_id)

    assert len(ungrounded_citations(report, {})) == 1


def test_a_signal_quoting_something_its_page_does_not_say_is_caught():
    # Signal Scout's citations hang off each signal rather than off findings,
    # so a digest that forgot to extend `_cited` would be a whole report type
    # this tier silently never looks at.
    from founder.agents.contracts import FoundersEdge, SignalDigest, SignalKind, SurfacedSignal

    source_id = uuid.uuid4()
    digest = SignalDigest(
        findings=[],
        sources=[
            Source(id=source_id, url="https://example.com/a", fetched_at=datetime.now(timezone.utc))
        ],
        confidence=0.6,
        signals=[
            SurfacedSignal(
                kind=SignalKind.COST_CURVE,
                summary="software prices collapsed",
                why_now="it happened this month",
                why_you=FoundersEdge(
                    fact_id=uuid.uuid4(), fact_value="sells dental software", why="their market"
                ),
                citation=Citation(source_id=source_id, quote="prices fell by 90 percent"),
                fit_score=0.9,
            )
        ],
    )

    ungrounded = ungrounded_citations(digest, {source_id: BODY})

    assert [c.quote for c in ungrounded] == ["prices fell by 90 percent"]


def test_a_proposal_whose_pain_evidence_is_invented_is_caught():
    # The gap Signal Scout's digest exposed was never only about Signal Scout:
    # Ideation's pain evidence hangs off the proposal, and while this function
    # walked `findings` itself, the most important citation the system makes —
    # the one saying somebody really has this problem — went unchecked.
    from founder.agents.contracts import FoundersEdge, IdeaProposal, IdeaProposals

    source_id = uuid.uuid4()
    report = IdeaProposals(
        findings=[],
        sources=[
            Source(id=source_id, url="https://example.com/a", fetched_at=datetime.now(timezone.utc))
        ],
        confidence=0.6,
        proposals=[
            IdeaProposal(
                title="Spend tracker",
                one_liner="track practice software spend",
                pain_evidence=Citation(source_id=source_id, quote="clinics are furious about this"),
                why_this_founder=FoundersEdge(
                    fact_id=uuid.uuid4(), fact_value="sells to clinics", why="their market"
                ),
                why_now="prices rose",
                first_customer="a clinic they already sell to",
            )
        ],
    )

    ungrounded = ungrounded_citations(report, {source_id: BODY})

    assert [c.quote for c in ungrounded] == ["clinics are furious about this"]

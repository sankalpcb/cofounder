"""Verify that cited quotes actually appear in the sources they point at.

This is the cheapest high-value check in the system. Because every claim
carries a source_id and every source is cached with its text, a fabricated
citation is caught by string comparison rather than by an LLM judge — no
model call, no cost, no calibration.
"""

import re
import uuid

from founder.agents.contracts import Citation, SpecialistReport

_WHITESPACE = re.compile(r"\s+")


def _normalise(text: str) -> str:
    """Fold case and collapse whitespace.

    Models reflow and re-case text when quoting. That is a formatting
    difference, not a fabrication, and treating it as one would make the
    check so noisy nobody would keep it switched on.
    """
    return _WHITESPACE.sub(" ", text).strip().lower()


def quote_is_supported(quote: str, body: str) -> bool:
    """True when ``quote`` appears in ``body``, ignoring case and whitespace."""
    normalised_body = _normalise(body)
    if not normalised_body:
        return False
    return _normalise(quote) in normalised_body


def ungrounded_citations(
    report: SpecialistReport, bodies: dict[uuid.UUID, str]
) -> list[Citation]:
    """Return every citation in ``report`` not supported by its source text.

    A citation whose source body is missing from ``bodies`` counts as
    ungrounded. Unverifiable is not the same as false, but letting it pass
    silently would defeat the purpose of the check.
    """
    return [
        citation
        for finding in report.findings
        for citation in finding.citations
        if not quote_is_supported(citation.quote, bodies.get(citation.source_id, ""))
    ]

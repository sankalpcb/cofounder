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

    ``report.citations()`` rather than a walk over ``findings``: not every
    report hangs its citations there. Ideation cites from each proposal's pain
    evidence, Competitor from each company and each grave, Signal Scout from
    each surfaced signal — and while this function walked findings itself,
    none of those were ever checked by the tier written to catch exactly them.
    """
    return [
        citation
        for citation in report.citations()
        if not quote_is_supported(citation.quote, bodies.get(citation.source_id, ""))
    ]

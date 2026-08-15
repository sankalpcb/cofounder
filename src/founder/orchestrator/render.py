"""Turn a dossier into something a founder reads in a terminal.

Presentation, not judgement: nothing here decides what is worth showing. Two
rules it does enforce, because both would otherwise mislead — every claim is
printed with the source number backing it, and a run that discarded claims
says so.
"""

import uuid

from founder.agents.contracts import MarketSize, ResearchDossier
from founder.agents.research import ResearchResult


def humanise_money(amount: float) -> str:
    """Abbreviate by magnitude. A TAM printed in full digits is unreadable."""
    for threshold, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(amount) >= threshold:
            return f"${amount / threshold:.1f}{suffix}"
    return f"${amount:,.0f}"


def _source_numbers(dossier: ResearchDossier) -> dict[uuid.UUID, int]:
    """Map source ids to the 1-based numbers shown against claims."""
    return {source.id: index for index, source in enumerate(dossier.sources, start=1)}


def _market_size_lines(size: MarketSize) -> list[str]:
    if size.derivation is not None:
        lines = [f"  {humanise_money(size.derivation.result)}  (derived)"]
        lines.append(f"  formula: {size.derivation.formula}")
        lines += [
            f"    {input.name} = {input.value:,.0f}  — \"{input.citation.quote}\""
            for input in size.derivation.inputs
        ]
        return lines
    return [
        f"  {humanise_money(size.low or 0)} – {humanise_money(size.high or 0)}  (estimated range)",
        f"  uncertainty: {size.uncertainty}",
    ]


def render_dossier(result: ResearchResult) -> str:
    dossier = result.dossier
    numbers = _source_numbers(dossier)
    lines: list[str] = []

    lines.append("FINDINGS")
    if dossier.findings:
        for finding in dossier.findings:
            refs = " ".join(f"[{numbers[c.source_id]}]" for c in finding.citations)
            lines.append(f"  • {finding.claim} {refs}")
    else:
        # Rendering an empty list as a blank section reads like a clean run.
        lines.append("  (no supported claims survived source verification)")

    lines += ["", "MARKET SIZE", *_market_size_lines(dossier.market_size)]
    lines += ["", "WHY NOW", f"  {dossier.why_now}"]

    lines += ["", "INCUMBENTS"]
    lines += [f"  • {name}" for name in dossier.incumbents] or ["  (none identified)"]

    lines += ["", "RISKS"]
    lines += [f"  • {risk}" for risk in dossier.risks] or ["  (none identified)"]

    if dossier.open_questions:
        lines += ["", "OPEN QUESTIONS"]
        lines += [f"  • {question}" for question in dossier.open_questions]

    if result.discarded:
        lines += ["", f"DISCARDED ({len(result.discarded)} unsupported by their sources)"]
        lines += [f"  ✗ {finding.claim}" for finding in result.discarded]

    lines += ["", "SOURCES"]
    lines += [f"  [{numbers[source.id]}] {source.url}" for source in dossier.sources]
    lines += ["", f"confidence: {dossier.confidence:.0%}"]

    return "\n".join(lines)

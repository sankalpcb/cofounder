"""Turn a dossier into something a founder reads in a terminal.

Presentation, not judgement: nothing here decides what is worth showing. Two
rules it does enforce, because both would otherwise mislead — every claim is
printed with the source number backing it, and a run that discarded claims
says so.
"""

import uuid
from collections.abc import Sequence

from founder.agents.contracts import MarketSize, ResearchDossier
from founder.agents.onboarding import OnboardingResult
from founder.agents.research import ResearchResult
from founder.memory.records import Idea, IdeaStatus, ProfileFact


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
            # One reference per source, however many passages were quoted from
            # it. A claim backed twice by one page is not a claim backed by
            # two sources, and "[3] [3]" is exactly how it would read.
            cited = dict.fromkeys(numbers[c.source_id] for c in finding.citations)
            refs = " ".join(f"[{number}]" for number in cited)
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


def render_profile(facts: Sequence[ProfileFact]) -> str:
    """What the system knows, grouped by kind, with provenance on every line.

    Provenance is printed rather than summarised away. A founder reading their
    own profile is the only person who can catch an inference that has drifted
    into being treated as something they said.
    """
    if not facts:
        return "Nothing known about this founder yet. `founder onboard` starts the interview."

    lines: list[str] = []
    for kind in sorted({fact.kind for fact in facts}, key=lambda kind: kind.value):
        lines.append(kind.value.upper())
        for fact in [fact for fact in facts if fact.kind is kind]:
            expiry = f", expires {fact.stale_after:%Y-%m-%d}" if fact.stale_after else ""
            lines.append(
                f"  • {fact.value}\n"
                f"      {fact.source}, confidence {fact.confidence:.1f}, "
                f"recorded {fact.observed_at:%Y-%m-%d}{expiry}"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


def render_ideas(ideas: Sequence[Idea]) -> str:
    """Every idea with its status, and for the dead ones, why.

    Dead ideas are listed alongside live ones rather than hidden. The kill
    reason is the most valuable thing in this store — it is what stops the
    same idea being proposed again six weeks later.
    """
    if not ideas:
        return "No ideas recorded yet. `founder idea add` records one."

    lines = []
    for idea in ideas:
        lines.append(f"  {idea.title} [{idea.status.value}] — {idea.one_liner}")
        if idea.status is IdeaStatus.KILLED:
            lines.append(f"      killed: {idea.kill_reason}")
    return "\n".join(lines)


def render_interview(result: OnboardingResult) -> str:
    """What the interview learned, and what it threw away learning it.

    Discards are shown for the same reason a research run shows them: a model
    inventing facts about a founder should be visible to that founder, not
    filtered into a log nobody reads.
    """
    lines = [f"Interview complete — {result.summary()}", ""]

    if result.saved:
        lines.append("LEARNED")
        lines += [
            f"  [{fact.kind.value}] {fact.value} ({fact.source}, confidence {fact.confidence:.1f})"
            for fact in result.saved
        ]
    else:
        lines.append("Nothing was recorded. Answers with specifics give the system something to hold.")

    if result.discarded:
        lines += ["", "DISCARDED (not supported by what you actually said)"]
        lines += [f"  ✗ [{fact.kind.value}] {fact.value}" for fact in result.discarded]

    return "\n".join(lines)

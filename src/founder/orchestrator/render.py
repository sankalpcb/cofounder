"""Turn a dossier into something a founder reads in a terminal.

Presentation, not judgement: nothing here decides what is worth showing. Two
rules it does enforce, because both would otherwise mislead — every claim is
printed with the source number backing it, and a run that discarded claims
says so.
"""

import uuid
from collections.abc import Mapping, Sequence

from founder.agents.competitor import CompetitorResult
from founder.agents.contracts import (
    WEEKLY_SIGNAL_CEILING,
    IdeaProposal,
    MarketSize,
    ResearchDossier,
    SpecialistReport,
    Verdict,
)
from founder.agents.critic import CritiqueResult
from founder.evals.calibration import MINIMUM_HAND_LABELS
from founder.agents.execution import ExecutionResult
from founder.agents.ideation import IdeationResult
from founder.agents.onboarding import OnboardingResult
from founder.agents.research import ResearchResult
from founder.agents.sourcing import Mining
from founder.agents.validation import ValidationResult
from founder.evals.labels import LabelBook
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


def _narrowing_lines(narrowing) -> list[str]:
    """SAM, SOM and growth, with the SOM marked as the guess it is.

    The SOM sits directly under a sourced SAM, which is exactly the position in
    which an unsourced number reads as a sourced one. So it never appears
    without the word "assumed" and without what would disprove it — the same
    rule the written deck follows, for the same reason.
    """
    lines = ["  SAM", *[f"  {line}" for line in _market_size_lines(narrowing.sam)]]

    som = narrowing.som
    lines += [
        "  SOM",
        f"    {humanise_money(som.value)}  ({som.share_of_sam:.0%} of SAM)",
        f"    assumed: {som.assumption.claim}",
        f"      rests on: {som.assumption.rests_on}",
        f"      falsified by: {som.assumption.falsified_by}",
    ]

    if narrowing.growth is not None:
        growth = narrowing.growth
        lines += [
            "  GROWTH",
            f"    {growth.cagr:.1%} CAGR over {growth.period}"
            f'  — "{growth.citation.quote}"',
        ]

    return lines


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
    if dossier.narrowing is not None:
        lines += ["", "SERVICEABLE MARKET", *_narrowing_lines(dossier.narrowing)]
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

    lines += _fabricated_lines(result.fabricated)

    lines += ["", "SOURCES"]
    lines += [f"  [{numbers[source.id]}] {source.url}" for source in dossier.sources]
    lines += ["", f"confidence: {dossier.confidence:.0%}", *_reading_line(result.mining)]

    return "\n".join(lines)


def _fabricated_lines(claims: Sequence[str]) -> list[str]:
    """Claims that cited a source number no page in the run answers to.

    Separate from the discard list because it is a different mistake and a
    worse one. A discarded claim rested on a real page that did not say what
    it was said to say; these rested on nothing at all.
    """
    if not claims:
        return []
    return [
        "",
        f"DROPPED ({len(claims)} citing a source that does not exist)",
        *[f"  ✗ {claim}" for claim in claims],
    ]


def _reading_line(mining: Mining) -> list[str]:
    """What the cheap reading pass cost and saved.

    Spec section 8 answers cost drift with "cost surfaced in CLI output", and
    a share kept is the honest unit: it is the fraction of page text that
    reached the expensive model. Pages kept in full are called out separately
    because they are the failure — a run falling back on everything has paid
    for a reading pass and saved nothing, and looks otherwise identical.
    """
    if not mining.read:
        return []

    pages = len(mining.reading) + len(mining.skipped)
    line = f"read {pages} pages, kept {mining.share_kept:.0%} of their text"
    if mining.skipped:
        line += f" — {len(mining.skipped)} nothing to do with the question"
    if mining.fell_back:
        line += f" — {len(mining.fell_back)} kept in full, unquotable"
    return [line]


def _numbered_sources(report: SpecialistReport) -> tuple[dict[uuid.UUID, int], list[str]]:
    """Source numbers, and the lines that spell them out.

    Every report that carries citations prints them the same way. Doing this
    once means a new specialist cannot accidentally ship a report whose claims
    are unattributed on screen even though they are attributed in the data.
    """
    numbers = {source.id: index for index, source in enumerate(report.sources, start=1)}
    lines = [f"  [{numbers[source.id]}] {source.url}" for source in report.sources]
    return numbers, lines


def _refs(numbers: dict[uuid.UUID, int], citations) -> str:
    """One reference per source, however many passages were quoted from it."""
    cited = dict.fromkeys(numbers[citation.source_id] for citation in citations)
    return " ".join(f"[{number}]" for number in cited)


def render_proposals(result: IdeationResult) -> str:
    """Ideas, each with the founder fact and the pain it rests on.

    Both pointers are printed. A proposal is only non-generic if a reader can
    see *which* thing about this founder it plays to, and an unprinted pointer
    is one nobody ever checks.
    """
    report = result.report
    numbers, source_lines = _numbered_sources(report)
    lines: list[str] = []

    if report.proposals:
        lines.append("PROPOSALS")
        for proposal in report.proposals:
            lines += [
                f"  • {proposal.title} — {proposal.one_liner}",
                f"      why you: {proposal.why_this_founder.why}",
                f"        based on: {proposal.why_this_founder.fact_value}",
                f"      pain: \"{proposal.pain_evidence.quote}\" "
                f"{_refs(numbers, [proposal.pain_evidence])}",
                f"      why now: {proposal.why_now}",
                f"      first customer: {proposal.first_customer}",
            ]

    if report.questions:
        # Not an error state. Asking is what this agent does instead of
        # inventing, and it should read as a deliberate answer.
        lines += ["", "BEFORE I CAN PROPOSE ANYTHING SPECIFIC"]
        lines += [f"  ? {question}" for question in report.questions]

    if result.discarded:
        lines += ["", f"DISCARDED ({len(result.discarded)} whose pain evidence was not in its source)"]
        lines += [f"  ✗ {proposal.title}" for proposal in result.discarded]

    if source_lines:
        lines += ["", "SOURCES", *source_lines]
    return "\n".join(lines)


def render_competitor_map(result: CompetitorResult) -> str:
    competitors = result.map
    numbers, source_lines = _numbered_sources(competitors)
    lines: list[str] = []

    # Either way this is the loudest thing on screen, because the alternative
    # reading — an open field — is the most expensive wrong conclusion here.
    # Which of the two is printed matters as much as printing one: they have
    # opposite remedies, and a live run spent a founder's attention on the
    # wrong one.
    if result.under_searched:
        lines += [
            "UNDER-SEARCHED — no live competitors and no graveyard.",
            "  That is almost never a real finding. Re-run with --broaden before believing it.",
            "",
        ]
    elif result.misread:
        lines += [
            f"MISREAD — {len(result.dropped_entries)} companies were named and none "
            f"survived its own quote.",
            "  The search found pages; the reading of them failed, so this is an empty",
            "  map rather than an empty field. Re-run as-is — broadening the search",
            "  would ask a different question of a tool that already answered.",
            "",
        ]

    lines.append("COMPETITORS")
    lines += [
        f"  • {c.name} — {c.what_they_do}"
        f"{f' ({c.pricing})' if c.pricing else ' (pricing not published)'}"
        f" {_refs(numbers, [c.citation])}"
        for c in competitors.competitors
    ] or ["  (none found alive)"]

    lines += ["", "GRAVEYARD"]
    lines += [
        f"  † {entry.name} — {entry.fate} {_refs(numbers, [entry.citation])}"
        for entry in competitors.graveyard
    ] or ["  (none found)"]

    lines += ["", "PRICING BANDS"]
    lines += [f"  • {band}" for band in competitors.pricing_bands] or ["  (none identified)"]

    lines += ["", "POSITIONING GAPS"]
    lines += [f"  • {gap}" for gap in competitors.positioning_gaps] or ["  (none identified)"]

    lines += ["", "MOAT", f"  {competitors.moat_assessment}"]

    if result.dropped_entries:
        lines += [
            "",
            f"DROPPED ({len(result.dropped_entries)} unsupported by their sources)",
            *[f"  ✗ {name}" for name in result.dropped_entries],
        ]

    lines += ["", "SOURCES", *source_lines]
    lines += ["", f"confidence: {competitors.confidence:.0%}", *_reading_line(result.mining)]
    return "\n".join(lines)


def render_validation(result: ValidationResult) -> str:
    plan = result.plan
    lines = [
        f"RISKIEST ASSUMPTION\n  {plan.riskiest_assumption}",
        "",
        f"WHERE THE EVIDENCE STANDS\n  {result.score.describe()}",
        "",
        "TESTS",
    ]
    for test in plan.tests:
        lines += [
            f"  • {test.assumption}",
            f"      how: {test.method}",
            f"      passes if: {test.threshold}",
        ]

    if plan.rejected_tests:
        # Above the interview script, because a founder who arrived with a
        # plan needs to see it refused before they read the replacement — and
        # because being told why your own test cannot fail is the single most
        # useful thing this agent produces.
        lines += ["", "TESTS NOT WORTH RUNNING"]
        for rejected in plan.rejected_tests:
            lines += [
                f"  ✗ {rejected.test}",
                f"      why it cannot fail: {rejected.why_it_cannot_fail}",
            ]

    lines += ["", "INTERVIEW SCRIPT"]
    lines += [f"  {index}. {question}" for index, question in enumerate(plan.interview_script, 1)]

    # Last and alone, because it is the line the founder will want to argue
    # with later, and it was written before they had a reason to.
    lines += ["", "KILL CRITERIA (set now, before any of this runs)", f"  {plan.kill_criteria}"]
    return "\n".join(lines)


def render_execution(result: ExecutionResult) -> str:
    plan = result.plan
    lines = ["MVP SCOPE", "  in:"]
    lines += [f"    • {item}" for item in plan.mvp_scope.included]
    lines += ["  deliberately out:"]
    lines += [f"    ✗ {item}" for item in plan.mvp_scope.excluded]

    lines += ["", "PRICING HYPOTHESIS", f"  {plan.pricing_hypothesis}"]
    lines += ["", "FIRST 10 CUSTOMERS", f"  {plan.first_10_channel}"]

    lines += ["", "NEXT ACTIONS"]
    for action in plan.next_actions:
        lines += [
            f"  • {action.action}",
            f"      {action.owner}, by {action.due:%Y-%m-%d} — done when: {action.done_when}",
        ]
    return "\n".join(lines)


#: A verdict is the one line a founder will read first, so it is not buried.
_VERDICT_BANNER = {
    Verdict.PROCEED: "VERDICT: PROCEED",
    Verdict.PIVOT: "VERDICT: PIVOT",
    Verdict.KILL: "VERDICT: KILL",
}


def render_critique(result: CritiqueResult) -> str:
    critique = result.critique
    numbers, source_lines = _numbered_sources(critique)

    lines = [_VERDICT_BANNER[critique.verdict], "", f"EVIDENCE WEIGHED\n  {result.score.describe()}"]

    if result.verdict_outruns_evidence:
        # The sycophancy tell, printed. Reported rather than corrected: see
        # CritiqueResult.verdict_outruns_evidence.
        lines += [
            "  ⚠ this proceed is not backed by any proof-strength evidence.",
        ]

    lines += ["", "FATAL FLAWS"]
    lines += [f"  • {flaw}" for flaw in critique.fatal_flaws]

    lines += ["", "GRAVEYARD", f"  {critique.graveyard_analysis}"]

    if critique.findings:
        lines += ["", "DISCONFIRMING EVIDENCE FOUND"]
        lines += [
            f"  • {finding.claim} {_refs(numbers, finding.citations)}"
            for finding in critique.findings
        ]

    lines += ["", "WHAT WOULD CHANGE MY MIND", f"  {critique.what_would_change_my_mind}"]

    if result.discarded:
        lines += ["", f"DISCARDED ({len(result.discarded)} unsupported by their sources)"]
        lines += [f"  ✗ {finding.claim}" for finding in result.discarded]

    # The Critic's most likely discard: it runs with no sources whenever the
    # web has nothing to say about an idea, and a model handed no sources may
    # still cite one. That costs the claim and never the verdict.
    lines += _fabricated_lines(result.fabricated)

    if source_lines:
        lines += ["", "SOURCES", *source_lines]
    lines += ["", f"confidence: {critique.confidence:.0%}"]
    return "\n".join(lines)


#: How many buried events a quiet week lists before it stops. Enough to show
#: the scout was working and what it decided against; not so many that the
#: suppressed list becomes the noise the ceiling exists to prevent.
_BURIED_SHOWN = 5


def render_digest(run) -> str:
    """A week of signals, or — far more often — an account of a quiet one.

    The hard part is the empty case. A silent week is the correct outcome
    (spec section 4.7), but a feature that prints nothing is indistinguishable
    from one that is broken, and both get muted. So a quiet week reports what
    it read, what it found, and why each thing stayed buried: the founder can
    tell a working scout from a broken one without reading the code.
    """
    result = run.result
    digest = result.digest
    numbers, source_lines = _numbered_sources(digest)
    lines: list[str] = []

    if digest.signals:
        lines.append("SIGNALS THIS WEEK")
        for signal in digest.signals:
            lines += [
                f"  ▲ [{signal.kind.value}] {signal.summary}",
                f"      why now: {signal.why_now}",
                f"      why you: {signal.why_you.why}",
                f"        based on: {signal.why_you.fact_value}",
                f"      \"{signal.citation.quote}\" {_refs(numbers, [signal.citation])}",
                f"      fit {signal.fit_score:.2f}",
            ]
        lines.append("")
        # Named rather than implied: this agent finds windows and hands them
        # over. Spec section 4.7 keeps one ideation engine, not two.
        lines.append("`founder ideate --about \"...\"` turns a window into ideas.")
    else:
        lines.append("Nothing worth interrupting you for this week.")

    lines += ["", _sweep_line(result, run.remaining)]

    buried = result.suppressed
    if buried:
        lines += ["", f"BURIED ({len(buried)})"]
        lines += [
            f"  · {event.summary} — {event.suppressed_because}"
            for event in buried[:_BURIED_SHOWN]
        ]
        if len(buried) > _BURIED_SHOWN:
            lines.append(f"  … and {len(buried) - _BURIED_SHOWN} more")

    if result.dropped:
        lines += [
            "",
            f"DROPPED ({len(result.dropped)} unquotable or citing something that does not exist)",
            *[f"  ✗ {dropped}" for dropped in result.dropped],
        ]

    if source_lines:
        lines += ["", "SOURCES", *source_lines]
    return "\n".join(lines)


def _sweep_line(result, remaining: int) -> str:
    """What the sweep cost and how much of the ceiling is left.

    The ceiling is printed even on a loud week, because a founder who sees two
    signals should be able to tell "that is all there was" from "that is all
    you are getting until Monday".
    """
    if not result.scanned:
        return "The sweep found no pages at all — that is a broken run, not a quiet week."

    found = len(result.detected)
    surfaced = len(result.digest.signals)
    return (
        f"read {result.scanned} pages, found {found} change event(s), surfaced "
        f"{surfaced} — {max(remaining - surfaced, 0)} of {WEEKLY_SIGNAL_CEILING} "
        f"left in this week's ceiling"
    )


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


def render_proposal_for_grading(proposal: IdeaProposal) -> str:
    """One proposal, alone, as a human and a judge both read it when grading.

    Separate from ``render_proposals`` and deliberately so. The rubric asks
    whether *this proposal* rests on something particular to the founder, and
    a screen holding three of them collects one label for three judgements —
    which is not a hand label anybody can compare a judge against.

    No source numbers, because there is no numbered list here to refer to; the
    pain quote is printed in full instead. Groundedness is tier 3's question
    and has already been asked by the time a proposal reaches this corpus.
    """
    return "\n".join(
        [
            f"{proposal.title} — {proposal.one_liner}",
            f"why this founder: {proposal.why_this_founder.why}",
            f"  based on: {proposal.why_this_founder.fact_value}",
            f'pain evidence: "{proposal.pain_evidence.quote}"',
            f"why now: {proposal.why_now}",
            f"first customer: {proposal.first_customer}",
        ]
    )


def render_calibration_status(books: Mapping[str, LabelBook], current: Mapping) -> str:
    """How far each rubric is from being allowed to report a number.

    Written as distance-to-gate rather than as a pass/fail, because the
    honest answer for a long while is "not yet, and here is how much is left".
    A status that said only "uncalibrated" would be true every day until it
    suddenly was not, and would never tell anybody how much labelling to do.
    """
    lines = ["TIER-4 CALIBRATION", ""]

    for name, book in sorted(books.items()):
        labelled, collected = len(book.labelled), len(book.entries)
        lines.append(f"  {name}")
        lines.append(
            f"    {labelled} of {collected} collected outputs labelled; "
            f"{MINIMUM_HAND_LABELS} labels needed"
        )

        calibration = book.calibration(current.get(name))
        if calibration is None:
            remaining = max(0, MINIMUM_HAND_LABELS - labelled)
            lines.append(
                "    never measured — "
                + (
                    f"label {remaining} more, then `founder calibrate {name}`"
                    if remaining
                    else f"enough labels to measure: `founder calibrate {name}`"
                )
            )
        elif calibration.is_trusted:
            lines.append(
                f"    ✓ reporting numbers — judge agrees with a human "
                f"{calibration.agreement:.0%} of the time"
            )
        else:
            lines.append(f"    ✗ not reporting numbers — it {calibration.why_untrusted()}")
            if calibration.disagreements:
                lines.append(
                    f"      {len(calibration.disagreements)} disagreements, "
                    f"which is what the rubric's wording gets fixed from"
                )
        lines.append("")

    return "\n".join(lines).rstrip()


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


def render_pitch(result) -> str:
    """The readiness line first, then the slides.

    Readiness leads because it is exactly what a full-looking deck hides. A
    founder who reads eleven complete slides and only then learns four of them
    are guesswork has already formed the impression the count exists to
    prevent — by then it reads as a caveat rather than as the headline.

    Unevidenced slides are marked in the left column rather than only counted,
    so the total at the top can be checked against the body without arithmetic.
    """
    deck = result.deck
    unevidenced, total = deck.readiness
    numbers, source_lines = _numbered_sources(deck)

    lines = [
        deck.idea_title,
        f"  {unevidenced} of {total} slides carry no verified evidence.",
        "",
    ]

    for slide in deck.slides:
        marker = " " if slide.is_evidenced else "!"
        lines.append(f"{marker} {slide.name} — {slide.headline}")
        for finding in slide.findings:
            lines.append(f"      {finding.claim} {_refs(numbers, finding.citations)}")
        for assumption in slide.assumptions:
            lines.append(f"      assumption: {assumption.claim}")
            lines.append(f"        falsified by: {assumption.falsified_by}")
        for gap in slide.gaps:
            lines.append(f"      you must supply: {gap}")
        lines.append("")

    if result.dropped_findings:
        # Reported for the same reason every other discard is: a run that
        # reached for evidence it did not have should be visible as such.
        lines.append(
            f"  {len(result.dropped_findings)} finding(s) were selected that no report "
            f"produced, and were dropped."
        )
        lines.append("")

    lines.append("SOURCES")
    lines.extend(source_lines)
    return "\n".join(lines)


def render_slide_for_grading(slide) -> str:
    """One slide, alone, as a human and a judge both read it when grading.

    Separate from ``render_pitch`` for the reason
    ``render_proposal_for_grading`` is separate from ``render_proposals``: the
    rubric asks whether *this slide* keeps what it knows apart from what it
    assumes, and a screen holding eleven of them collects one label for eleven
    judgements.

    Quotes in full rather than source numbers, because there is no numbered
    list here to refer to.
    """
    lines = [f"{slide.name} — {slide.headline}"]
    for finding in slide.findings:
        quotes = "; ".join(f'"{citation.quote}"' for citation in finding.citations)
        lines.append(f"finding: {finding.claim} — {quotes}")
    for assumption in slide.assumptions:
        lines.append(f"assumption: {assumption.claim}")
        lines.append(f"  rests on: {assumption.rests_on}")
        lines.append(f"  falsified by: {assumption.falsified_by}")
    for gap in slide.gaps:
        lines.append(f"gap: {gap}")
    return "\n".join(lines)

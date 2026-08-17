"""The deck as a file. Spec P9.

Its own module rather than another function in ``render.py``, which is long
already and is about terminal output. This produces a document the founder
edits and shows to someone, and the audience is what makes it a different job:
the readiness line and the assumption markers exist for the reader who was not
in the room when the run happened.
"""

from founder.agents.contracts import Assumption, MarketNarrowing, PitchDeck, Slide


def pitch_markdown(deck: PitchDeck) -> str:
    """Write the deck out, with every assumption marked as one.

    An assumption printed like a finding would defeat, at the last possible
    moment and in the only artefact that leaves this machine, every mechanism
    upstream that kept the two apart.
    """
    unevidenced, total = deck.readiness
    lines = [
        f"# {deck.idea_title}",
        "",
        # "Carry no verified evidence" rather than "rest on assumptions". A
        # live run returned eleven headlines with no assumptions and no gaps on
        # any of them: the count was right and the sentence was not, because
        # those slides rested on nothing at all. Claiming they held assumptions
        # overstated what the deck contained, which is the one direction this
        # document must never err in.
        f"> **{unevidenced} of {total} slides carry no verified evidence.** "
        f"Everything marked *Assumption* below is unsourced by design, and says "
        f"what would prove it wrong.",
        "",
    ]

    if deck.narrowing is not None:
        lines += _sizing(deck.narrowing)

    for slide in deck.slides:
        lines += _slide(slide)

    if deck.unit_economics:
        lines += ["## Unit economics", ""]
        lines += [line for a in deck.unit_economics for line in _assumption(a)]

    if deck.ask is not None:
        lines += ["## The ask", ""]
        lines += _assumption(deck.ask)

    return "\n".join(lines).rstrip() + "\n"


def _slide(slide: Slide) -> list[str]:
    lines = [f"## {slide.name}", "", f"**{slide.headline}**", ""]

    for finding in slide.findings:
        quotes = "; ".join(f'"{citation.quote}"' for citation in finding.citations)
        lines.append(f"- {finding.claim} — {quotes}")
    if slide.findings:
        lines.append("")

    for assumption in slide.assumptions:
        lines += _assumption(assumption)

    for gap in slide.gaps:
        lines.append(f"- *You must supply:* {gap}")
    if slide.gaps:
        lines.append("")

    return lines


def _assumption(assumption: Assumption) -> list[str]:
    """One assumption, labelled, with both of the things that make it one."""
    return [
        f"- **Assumption —** {assumption.claim}",
        f"  - Rests on: {assumption.rests_on}",
        f"  - Falsified by: {assumption.falsified_by}",
        "",
    ]


def _sizing(narrowing: MarketNarrowing) -> list[str]:
    """SAM, SOM and growth, with the SOM's assumption travelling beside it.

    The SOM is the figure most likely to be read as research — it is a number
    with a percentage next to it — and it is the one figure here that no source
    supports. So it is never printed without its assumption underneath.
    """
    lines = ["## Market sizing", ""]

    if narrowing.growth is not None:
        lines.append(
            f"- Growth: {narrowing.growth.cagr:.1%} CAGR over {narrowing.growth.period} "
            f'— "{narrowing.growth.citation.quote}"'
        )

    lines.append(
        f"- SOM: {narrowing.som.value:,.0f} "
        f"({narrowing.som.share_of_sam:.0%} of SAM)"
    )
    lines.append("")
    lines += _assumption(narrowing.som.assumption)
    return lines

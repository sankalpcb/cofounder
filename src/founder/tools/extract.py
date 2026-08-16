"""Page extraction via Tavily.

The companion to `search.py`, and built the same way: parsing separate from
transport, so the parser is tested for real and the HTTP client is injected.

What it exists for is the onboarding interview. A founder who has a LinkedIn
profile has already written the answer to "what have you done" more carefully
than they will type it at a prompt, and asking them to paste it is asking them
to fetch something the system can fetch itself.

The care here is all in `usable_text`. What comes back is a whole rendered
page, and most of a rendered page is furniture — navigation, sign-in links,
avatars, and the `N/A` that LinkedIn returns for every section the founder
left blank. Furniture is quotable, which is the problem: the interview's one
defence against invention is that a fact must quote its source, and that
defence is worth nothing if the source is a navigation menu.
"""

import re
from dataclasses import dataclass, field
from typing import Protocol

from founder.telemetry import NullTracer, Tracer
from founder.tools.search import Transport

TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"

#: Below this much real text, a page is furniture and nothing else. Set above
#: the length of a page that is all chrome and below that of the shortest
#: About section worth reading, which leaves it comfortably approximate: the
#: cost of being wrong either way is one question asked or not asked.
MIN_USABLE_CHARS = 200


@dataclass(frozen=True)
class Page:
    """A fetched page, scrubbed down to what the founder actually wrote."""

    url: str
    title: str
    body: str


@dataclass(frozen=True)
class ExtractOutcome:
    """What came back, and what did not.

    Failures are carried rather than raised. One dead link should not cost a
    founder the three that worked, and the interview needs the list so it can
    say which URLs it could not read.
    """

    pages: list[Page] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


class Extractor(Protocol):
    """The extraction surface onboarding needs. Injected so tests use a fake."""

    def extract(self, urls: list[str]) -> ExtractOutcome: ...


#: `![alt](url)`. Avatars and badges, which carry no text and plenty of
#: characters — enough of them to push a page of pure chrome over any
#: length threshold.
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")

#: `[text](url)`, unwrapped to its text rather than dropped. On a LinkedIn
#: profile every employer is a link on a line of its own, so dropping them
#: leaves "Co-founder, 1975 - Present" attached to nobody. What this lets
#: through is navigation text — "Sign in", "Skip to content" — which is
#: harmless where a missing employer is not.
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")

#: Leading list markers and blockquote arrows, so `* [Overview](/x)` is
#: recognised as the navigation item it is.
_LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d+\.|>)\s*")

_BLANK_RUN = re.compile(r"\n{3,}")


def _unwrap(line: str) -> str:
    """The line with its links reduced to their text."""
    return _LINK.sub(r"\1", line)


def _is_furniture(line: str) -> bool:
    """True for a line with nothing left in it, or a literal N/A."""
    stripped = _unwrap(line).strip()
    if not stripped:
        return False
    if stripped == "N/A":
        return True
    return not re.search(r"\w", _LIST_MARKER.sub("", stripped))


def _is_heading(line: str) -> bool:
    return line.lstrip().startswith("#")


def _depth(line: str) -> int:
    """How many `#` a heading carries. Deeper is a subsection of shallower."""
    return len(line.lstrip()) - len(line.lstrip().lstrip("#"))


def usable_text(body: str) -> str:
    """The page with its furniture removed.

    Three passes, each earning its place against a real page: image embeds go
    because a GitHub profile is mostly avatars, link-only lines go because a
    navigation menu is mostly links, and a heading whose section is now empty
    goes because LinkedIn emits one for every section a founder skipped.
    """
    lines = [
        _unwrap(line)
        for line in _IMAGE.sub("", body).splitlines()
        if not _is_furniture(line)
    ]

    kept: list[str] = []
    for index, line in enumerate(lines):
        if _is_heading(line) and not _section_has_content(lines, index):
            continue
        kept.append(line)

    return _BLANK_RUN.sub("\n\n", "\n".join(kept)).strip()


def _section_has_content(lines: list[str], heading: int) -> bool:
    """Whether this heading has anything under it before the next one at its level.

    A deeper heading counts as content: `## Experience` on a LinkedIn profile
    is followed by a `###` per role and no prose of its own, and dropping it
    leaves the roles under it with nothing saying they are roles.
    """
    level = _depth(lines[heading])
    for line in lines[heading + 1 :]:
        if _is_heading(line):
            if _depth(line) <= level:
                return False
            return True
        if line.strip():
            return True
    return False


def parse_extract_response(payload: dict) -> ExtractOutcome:
    """Convert a Tavily extract response into pages, demoting the useless ones.

    A page that survives scrubbing with nothing left is reported as a failure
    rather than dropped. The two are different to the caller: a URL that
    failed is one the founder can still be asked about, and a URL that
    silently vanished is one they will never learn was not read.
    """
    pages: list[Page] = []
    failed: list[str] = [raw["url"] for raw in payload.get("failed_results", [])]

    for raw in payload.get("results", []):
        body = usable_text(raw.get("raw_content") or "")
        if len(body) < MIN_USABLE_CHARS:
            failed.append(raw["url"])
            continue
        pages.append(Page(url=raw["url"], title=raw.get("title") or "", body=body))

    return ExtractOutcome(pages=pages, failed=failed)


class TavilyExtract:
    def __init__(self, api_key: str, transport: Transport, tracer: Tracer | None = None):
        self._api_key = api_key
        self._transport = transport
        self._tracer = tracer or NullTracer()

    def extract(self, urls: list[str]) -> ExtractOutcome:
        if not urls:
            return ExtractOutcome()

        # The URLs and the counts, never the headers — same reasoning as the
        # search tool: a key that rides along in a trace has been published to
        # everyone who can read traces.
        with self._tracer.step("tavily extract", input={"urls": urls}) as step:
            payload = self._transport.post(
                TAVILY_EXTRACT_URL,
                json={"urls": urls},
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                },
            )
            outcome = parse_extract_response(payload)
            step.update(output={"pages": len(outcome.pages), "failed": len(outcome.failed)})
            return outcome

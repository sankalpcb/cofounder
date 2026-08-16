"""Page extraction via Tavily, against a fake transport.

The assertions are about what the onboarding interview can trust. A page that
came back as boilerplate must be reported as a failure rather than passed off
as the founder's own writing: a fact quoted from a navigation menu is exactly
the plausible generality the interview exists to keep out of memory.

The fixtures are trimmed from real Tavily responses — the `N/A` filler and the
image-embed noise are what the API actually returns, not an invented shape.
"""

from founder.tools.extract import (
    MIN_USABLE_CHARS,
    TAVILY_EXTRACT_URL,
    ExtractOutcome,
    Page,
    TavilyExtract,
    parse_extract_response,
    usable_text,
)

LINKEDIN = "https://www.linkedin.com/in/awong/"
GITHUB = "https://github.com/awong"

#: Long enough to clear MIN_USABLE_CHARS, because a real About section is.
#: A fixture shorter than the threshold would test the threshold instead of
#: the parsing.
ABOUT = (
    "I built the payments stack at Acme, which moved about forty million a "
    "year across two hundred dental clinics. Before that I was the second "
    "engineer at a logistics startup that did not work out, and I spent four "
    "years writing firmware for medical devices, which is where I learned to "
    "care about testing."
)


def payload(*results, failed=()):
    return {
        "results": [
            {"url": url, "title": title, "raw_content": body} for url, title, body in results
        ],
        "failed_results": [{"url": url, "error": "timeout"} for url in failed],
    }


def test_a_page_with_prose_is_returned_with_its_url_and_title():
    outcome = parse_extract_response(payload((LINKEDIN, "Ada Wong", f"## About\n{ABOUT}")))

    assert outcome.pages == [Page(url=LINKEDIN, title="Ada Wong", body=f"## About\n{ABOUT}")]
    assert outcome.failed == []


def test_a_url_tavily_could_not_fetch_is_reported_as_failed():
    outcome = parse_extract_response(payload(failed=[GITHUB]))

    assert outcome.pages == []
    assert outcome.failed == [GITHUB]


def test_empty_sections_are_stripped_so_nothing_can_be_quoted_from_them():
    # LinkedIn returns every section a founder left blank as a literal `N/A`.
    # Fed to the model, those become facts with a quote that checks out and a
    # meaning that does not.
    body = f"## About\n{ABOUT}\n\n## Publications\nN/A\n\n## Languages\nN/A"

    assert usable_text(body) == f"## About\n{ABOUT}"


def test_image_embeds_are_stripped():
    # A GitHub profile is mostly avatars and achievement badges.
    body = (
        "![@awong](https://avatars.githubusercontent.com/u/1?s=64)\n\n"
        "I maintain the Linux kernel."
    )

    assert usable_text(body) == "I maintain the Linux kernel."


def test_a_page_that_is_all_boilerplate_is_a_failure_not_a_page():
    # The GitHub case: two hundred characters of sign-in links and nav menu,
    # and nothing the founder wrote. Better to ask them than to quote it.
    chrome = "[Skip to content](#start-of-content)\n\n## Navigation Menu\n\n[Sign in](/login)\n"
    assert len(usable_text(chrome)) < MIN_USABLE_CHARS

    outcome = parse_extract_response(payload((GITHUB, "awong", chrome)))

    assert outcome.pages == []
    assert outcome.failed == [GITHUB]


class FakeTransport:
    """Records what it was posted, and returns a canned payload."""

    def __init__(self, response=None) -> None:
        self.response = response or payload()
        self.calls: list[tuple[str, dict, dict]] = []

    def post(self, url: str, json: dict, headers: dict) -> dict:
        self.calls.append((url, json, headers))
        return self.response


def test_the_urls_are_posted_to_tavily_and_the_key_rides_in_the_header():
    transport = FakeTransport(payload((LINKEDIN, "Ada Wong", f"## About\n{ABOUT}")))

    outcome = TavilyExtract("sk-secret", transport).extract([LINKEDIN])

    url, body, headers = transport.calls[0]
    assert url == TAVILY_EXTRACT_URL
    assert body == {"urls": [LINKEDIN]}
    # Not in the body: a key in a request payload is a key in every log and
    # cache that payload passes through.
    assert headers["Authorization"] == "Bearer sk-secret"
    assert outcome.pages[0].url == LINKEDIN


def test_no_urls_means_no_request():
    # A founder who gave no links should not cost an API call to learn that.
    transport = FakeTransport()

    outcome = TavilyExtract("sk-secret", transport).extract([])

    assert transport.calls == []
    assert outcome == ExtractOutcome()


def test_a_link_keeps_its_text_because_the_text_is_usually_the_employer():
    # Found against a real LinkedIn page: every company on it is a link, on a
    # line of its own. Dropping link-only lines took the employers with them
    # and left "Co-founder, 1975 - Present" attached to nobody.
    body = (
        "### Co-founder  \n"
        "[Microsoft](https://www.linkedin.com/company/microsoft)  \n"
        "1975 - Present"
    )

    assert "Microsoft" in usable_text(body)


def test_a_heading_survives_when_what_follows_it_is_a_subsection():
    # Also found against the real page: `## Experience` was dropped because
    # the next line was `### Co-founder` rather than prose, so the roles under
    # it arrived with nothing saying they were roles.
    body = "## Experience\n\n### Co-founder\nI wrote the first compiler.\n\n## Languages\nN/A"

    scrubbed = usable_text(body)

    assert scrubbed.startswith("## Experience")
    assert "## Languages" not in scrubbed

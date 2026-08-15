"""Runtime configuration, read once at the edge and passed down explicitly.

Nothing below this module reads the environment. Agents, tools and stores take
what they need as arguments, which is what lets tiers 1-3 run with no secrets
present at all.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field


class ConfigError(Exception):
    """Raised when required configuration is absent or blank."""


@dataclass(frozen=True)
class Settings:
    #: ``repr=False`` on every secret: settings appear in tracebacks and debug
    #: logs, and a key that rides along there has effectively been published.
    tavily_api_key: str = field(repr=False)
    database_url: str
    llama_api_key: str | None = field(default=None, repr=False)


#: Required for any run. The model provider key is deliberately absent: tiers
#: 1-3 make no model calls, so demanding it would block the tests that run on
#: every commit.
_REQUIRED = ("TAVILY_API_KEY", "DATABASE_URL")


def load_settings(env: Mapping[str, str]) -> Settings:
    """Build settings from ``env``, reporting every missing variable at once.

    Collecting all failures rather than raising on the first means a fresh
    checkout learns everything it is missing in one run.
    """
    present = {key: value.strip() for key, value in env.items() if value and value.strip()}

    missing = [name for name in _REQUIRED if name not in present]
    if missing:
        raise ConfigError(f"missing required configuration: {', '.join(missing)}")

    return Settings(
        tavily_api_key=present["TAVILY_API_KEY"],
        database_url=present["DATABASE_URL"],
        llama_api_key=present.get("LLAMA_API_KEY"),
    )

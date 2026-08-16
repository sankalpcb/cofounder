"""Runtime configuration, read once at the edge and passed down explicitly.

Nothing below this module reads the environment. Agents, tools and stores take
what they need as arguments, which is what lets tiers 1-3 run with no secrets
present at all.

Only the database is required to load. Every other key is required by the
commands that actually use it: listing a stored profile needs no search key,
and refusing to run without one would be a demand the work does not justify.
Commands state their own needs through ``require``, so a missing variable is
still named at startup rather than surfacing as a 401 several calls deep.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field


class ConfigError(Exception):
    """Raised when required configuration is absent or blank."""


#: Environment variable to the attribute it fills. One mapping, so a command
#: naming a variable cannot name one that does not exist.
_VARIABLES = {
    "DATABASE_URL": "database_url",
    "TAVILY_API_KEY": "tavily_api_key",
    "META_API_KEY": "meta_api_key",
    "LANGFUSE_PUBLIC_KEY": "langfuse_public_key",
    "LANGFUSE_SECRET_KEY": "langfuse_secret_key",
    "LANGFUSE_HOST": "langfuse_host",
}


@dataclass(frozen=True)
class Settings:
    database_url: str
    #: ``repr=False`` on every secret: settings appear in tracebacks and debug
    #: logs, and a key that rides along there has effectively been published.
    tavily_api_key: str | None = field(default=None, repr=False)
    meta_api_key: str | None = field(default=None, repr=False)
    #: Tracing. Never required, by anything: a run that refused to start
    #: because the trace server was not configured would be demanding something
    #: the work does not need. Absent tracing is a valid state.
    langfuse_public_key: str | None = field(default=None, repr=False)
    langfuse_secret_key: str | None = field(default=None, repr=False)
    langfuse_host: str | None = None

    def require(self, *variables: str) -> None:
        """Raise unless every named variable is present.

        Reports all absent variables at once: fixing one per failed run is a
        slow way to learn what a command needs.
        """
        absent = [name for name in variables if not getattr(self, _VARIABLES[name])]
        if absent:
            raise ConfigError(f"missing required configuration: {', '.join(absent)}")


#: Needed by every command, because every command reads or writes memory.
_REQUIRED = ("DATABASE_URL",)


def load_settings(env: Mapping[str, str]) -> Settings:
    """Build settings from ``env``, reporting every missing variable at once."""
    present = {key: value.strip() for key, value in env.items() if value and value.strip()}

    missing = [name for name in _REQUIRED if name not in present]
    if missing:
        raise ConfigError(f"missing required configuration: {', '.join(missing)}")

    return Settings(
        database_url=present["DATABASE_URL"],
        tavily_api_key=present.get("TAVILY_API_KEY"),
        meta_api_key=present.get("META_API_KEY"),
        langfuse_public_key=present.get("LANGFUSE_PUBLIC_KEY"),
        langfuse_secret_key=present.get("LANGFUSE_SECRET_KEY"),
        langfuse_host=present.get("LANGFUSE_HOST"),
    )

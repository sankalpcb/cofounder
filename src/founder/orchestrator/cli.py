"""CLI entry point.

The orchestrator is API-first by design (spec section 2), so this module holds
wiring and presentation only — no research logic. A FastAPI entry point later
builds the same objects and calls the same agent.
"""

import os
import uuid

import typer

from founder.agents.research import MarketResearch, ResearchError
from founder.config import ConfigError, Settings, load_settings
from founder.memory.store import MemoryStore, PostgresStore
from founder.models import ModelClient, ModelError
from founder.orchestrator.render import render_dossier
from founder.tools.search import RequestsTransport, TavilySearch

app = typer.Typer(help="An agentic system that assists founders through the startup journey.")


def build(settings: Settings) -> tuple[MemoryStore, MarketResearch]:
    """Construct the real dependency graph. Replaced wholesale in tests."""
    store = PostgresStore(settings.database_url)
    agent = MarketResearch(
        search=TavilySearch(api_key=settings.tavily_api_key, transport=RequestsTransport()),
        model=ModelClient(api_key=settings.llama_api_key),
        store=store,
    )
    return store, agent


def _load_env_file() -> None:
    """Read .env into the environment, without overriding what is already set."""
    from pathlib import Path

    env_file = Path.cwd() / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


@app.callback()
def main() -> None:
    """Founder agent. Specialists are added as subcommands as they land."""


@app.command()
def research(
    topic: str = typer.Argument(..., help="What to research, e.g. 'dental practice software'"),
    founder: str = typer.Option("me", help="Founder handle this run belongs to."),
    max_results: int = typer.Option(8, help="How many sources to gather."),
) -> None:
    """Produce a cited market dossier on TOPIC."""
    _load_env_file()

    try:
        settings = load_settings(os.environ)
        if settings.llama_api_key is None:
            # Loading tolerates a missing model key because tiers 1-3 never
            # call a model. This command does, so it says which variable is
            # missing now rather than failing inside the provider SDK later.
            raise ConfigError("missing required configuration: LLAMA_API_KEY")
    except ConfigError as exc:
        # Configuration problems are the founder's to fix, so they get a
        # sentence rather than a stack trace.
        typer.echo(f"Configuration error: {exc}")
        raise typer.Exit(code=1)

    store, agent = build(settings)
    founder_id: uuid.UUID = store.ensure_founder(founder)

    try:
        result = agent.research(topic=topic, founder_id=founder_id, max_results=max_results)
    except (ResearchError, ModelError) as exc:
        typer.echo(f"Research failed: {exc}")
        raise typer.Exit(code=1)

    typer.echo(render_dossier(result))


if __name__ == "__main__":  # pragma: no cover
    app()

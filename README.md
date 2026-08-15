# cofounder

An agentic system that assists founders through the startup journey: generating
ideas, researching markets, designing validation experiments, planning
execution, and arguing against bad ideas.

An orchestrator plans and routes work to specialist agents. Each specialist is
stateless — it receives a task brief plus a memory slice, works with its tools,
and returns a **typed report**. Free text is never a valid return value.

The memory, not the agents, is the differentiating asset: the system knows what
this specific founder has tried, what failed, and where their edge lies.

Full design: [`docs/superpowers/specs/2026-08-15-founder-agent-design.md`](docs/superpowers/specs/2026-08-15-founder-agent-design.md).

## Status — M0 (spine)

Market Research is the one specialist built end to end. Complete: package
skeleton, model adapter, config, CLI, Postgres schema for all seven stores, and
eval tiers 1–3 in CI.

Verified live end to end: `founder research "<topic>"` returns a cited dossier
built from real search results, with unsupported claims discarded.

The three tiers resolve to `muse-spark-1.2-contributor`, `muse-spark-1.2` and
`muse-spark-1.1` on Meta's Model API. Next up is M1 — the remaining six memory
stores, slice assembly, and the founder onboarding interview.

## Quickstart

```bash
docker compose up -d          # Postgres + pgvector on :5433, migrations auto-applied
uv sync
cp .env.example .env          # then fill in the keys
uv run founder research "dental practice management software market"
```

## How a claim earns its place

The design fights one failure mode above all others: a confident, unsourced
number. Three mechanisms, in order of how much work they do:

1. **The model cites sources by index, never by id.** It sees numbered sources
   and writes `[1]`; the agent resolves that against pages actually fetched in
   this run. A fabricated `source_id` is not something the model can express —
   it has no way to spell an id that did not come from a real page.
2. **Every quote is checked against the cached page text** before its claim
   enters the dossier. Because sources are cached with their bodies, this is a
   string comparison — no judge, no cost, no calibration. Unsupported claims are
   discarded and *reported as discarded*, since how much a run threw away is the
   clearest read on source quality.
3. **Arithmetic runs in code, not in the model.** A market size is either a
   derivation whose every input is sourced — recomputed here from those inputs —
   or a range with stated uncertainty. A bare point estimate cannot be
   constructed; the type rejects it.

## Tests

```bash
uv run pytest                 # tiers 1-3: free, no LLM, no network
uv run pytest -m live         # hits real APIs, costs quota
```

| Tier | Checks | Cadence |
|---|---|---|
| 1 Contract | Schema validity, required fields | every commit |
| 2 Tool | Parsers and transports against fakes | every commit |
| 3 Groundedness | Every citation's quote appears in its cached source | every commit |
| 4 Rubric | Subjective quality via calibrated judge | nightly (M3) |
| 5 Adversarial | One suite per named failure mode | pre-release (M3) |

The `db` marker covers the store contract, which runs against both the
in-memory and Postgres implementations so the test fake cannot drift from the
real thing. It skips when no database is reachable.

## Layout

| Package | Owns |
|---|---|
| `orchestrator/` | Planning, routing, synthesis, CLI |
| `agents/` | Specialists: prompt, tool allowlist, output schema |
| `tools/` | Search, fetch, scrape. Pure functions, no LLM |
| `memory/` | Seven stores, slice assembly, retrieval |
| `models/` | Provider adapter, tier routing, capability declarations |

Provider agnosticism is a hard requirement: every model call goes through
`models/`, and no provider SDK is imported outside it. Agents ask for a
capability tier — strong, mid, cheap — never a vendor.

# Observability: Langfuse

**Status:** design, approved 2026-08-16
**Amends:** `2026-08-15-founder-agent-design.md` sections 2, 5 and 8

---

## 1. Overview

The system currently reports what a run produced and almost nothing about how
it got there. A dossier arrives with findings; whether that took four model
calls or forty, whether the cheap mining pass earned its keep on this
particular run, whether the Critic needed the schema-correction retry — none of
it survives the process that produced it. `render.py` hand-computes a few of
these numbers for the CLI, one shape per command, and they vanish when the
terminal scrolls.

This adds a trace per run: a tree of spans covering every orchestrator step,
every tool call and every model call, written to a self-hosted Langfuse.

### Goals

- One trace per command, with agent steps nested under it and model calls
  nested under those.
- Real token counts per call, tagged with the tier and lane that call resolved
  to, so the cheap/strong ratio section 5 forecasts becomes a measured number.
- Schema-violation and truncation retries visible as distinct observations.
- Tiers 1–3 keep running with no secrets, no network and no observability SDK.

### Non-goals

- Dollar cost. See section 4.
- Tracing agent-internal phases. See section 5.
- Alerting, dashboards or any consumer of this data beyond the Langfuse UI.

---

## 2. Placement, and the rule it follows

Section 2 of the main spec makes provider agnosticism a hard requirement: every
model call goes through `models/`, and no provider SDK is imported outside that
package. The reasoning was never specific to model vendors — it is that a
vendor's shapes spread through a codebase by being convenient, and by the time
swapping one is worth doing it is no longer possible.

An observability vendor spreads the same way and faster, because tracing wants
to be everywhere by nature. So the same rule applies, stated for this case:

> **Every observation goes through `telemetry/`, which exposes one interface.
> No observability SDK is imported outside that package.**

Concretely, `import langfuse` appears in exactly one file in the repository,
and a `langfuse` symbol appears in no signature, no type annotation and no
argument shape anywhere else.

### Package

| File | Contents |
|---|---|
| `telemetry/tracer.py` | The port: `Tracer`, `Span`, `Generation`, `Usage`. Stdlib and `typing` only. |
| `telemetry/null.py` | `NullTracer` — every method a no-op returning a null span. The default everywhere. |
| `telemetry/langfuse.py` | The Langfuse adapter. The only importer of the SDK. |

`telemetry/langfuse.py` shares a name with the package it imports. Python 3's
absolute imports make this unambiguous — `from langfuse import Langfuse` inside
that file resolves to the installed distribution — and the name matches how
`memory/postgres.py` is named for the thing it adapts.

---

## 3. The port

```python
@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


class Span(Protocol):
    def update(self, *, output: Any = None,
               metadata: Mapping[str, Any] | None = None) -> None: ...


class Generation(Span, Protocol):
    def update(self, *, output: Any = None, usage: Usage | None = None,
               metadata: Mapping[str, Any] | None = None) -> None: ...


class Tracer(Protocol):
    def run(self, name: str, *, input: Any = None, user_id: str | None = None,
            session_id: str | None = None,
            metadata: Mapping[str, Any] | None = None) -> ContextManager[Span]: ...

    def step(self, name: str, *, input: Any = None,
             metadata: Mapping[str, Any] | None = None) -> ContextManager[Span]: ...

    def generation(self, name: str, *, model: str, input: Any,
                   metadata: Mapping[str, Any] | None = None) -> ContextManager[Generation]: ...

    def flush(self) -> None: ...
```

Three verbs, because the system has exactly three things worth distinguishing:
a whole run, a step within it, and a call to a model. A tool call is a `step`;
it does not need a fourth verb to be legible in a trace.

`Usage` is our own dataclass rather than Langfuse's `usage_details` mapping.
Passing the vendor's dict shape through the port would mean every call site
was writing Langfuse's schema while nominally talking to ours, which is a seam
that exists on paper only.

---

## 4. What a trace looks like

`founder idea run`:

```
run: idea run                        user=me  session=<idea uuid>
├─ step: assemble slice              when=before
├─ step: research                    input={topic}
│  ├─ step: tavily search            output={results: 8}
│  ├─ generation: MinedPassages      tier=cheap    (×N)
│  └─ generation: ResearchDossier    tier=strong
├─ step: file evidence               output={evidence_written: 6}
├─ step: assemble slice              when=at critique
├─ step: critique
│  └─ generation: Critique           tier=strong  lane=contrarian
└─ step: record verdict
```

**Generations are named for the schema they asked for.** ``ModelClient`` is
the layer that opens them and it does not know which agent called it; asking
every agent to say so would put a tracer in twelve signatures to buy a nicer
label. The schema name is what that layer honestly knows, and it is
informative — ``ResearchDossier`` and ``Critique`` say what the call was for.
The step above each generation supplies the rest.

**Identity.** `user_id` is the founder handle. `session_id` is the active
idea's uuid, so re-running an idea weeks later lands beside the original run
rather than in an unrelated trace — which is the comparison the 30-day
`VERDICT_REVISIT_DAYS` cycle exists to invite. Scheduled scout sweeps have no
idea, and use the sweep date instead.

**Retries.** `ModelClient.structured` retries once on a schema violation and
once on a truncated reply. Today both are invisible: the call either returns or
raises. Each attempt becomes its own generation, the second named
`… (retry: schema)` or `… (retry: truncated)`. The main spec asserts things
about how often these models need the correction round; this is what would make
that a count rather than an impression.

**Generation metadata.** Every generation carries `tier`, `lane`, `model_id`,
`provider` and the Pydantic schema name it was asked for. The tier tag is what
turns section 5's forecast — 60–70% of token volume moving to the cheap tier —
into something readable off a chart.

**Cost is deliberately absent.** Token counts come off the litellm response's
`usage` and are real. Dollar cost does not: `muse-spark-1.2-contributor` is
reached through litellm's `openai` adapter aimed at a custom base, so litellm
holds no price for it and `completion_cost()` returns zero. `cost_details` is
therefore left unset rather than filled with a zero that would render as a
free run. When real per-token prices are known they belong in one mapping in
`models/registry.py` beside the specs, and the field fills in from there.

---

## 5. Where spans are opened

Only two kinds of code hold a `Tracer`.

| Layer | Opens | Files |
|---|---|---|
| Orchestrator | `run`, `step` | `cli.py`, `pipeline.py`, `session.py`, `scheduled.py` |
| Leaves | `generation`, `step` | `models/client.py`, `tools/search.py` |

**No agent module changes.** The Langfuse Python SDK is v4 and built on
OpenTelemetry, so `start_as_current_observation` sets the current span in
context and anything created deeper in the call stack nests under it
automatically. The system is entirely synchronous and single-threaded — there
is no `async def` and no thread pool anywhere in `src/` — so implicit context
propagation is sound here in a way it would not be in a concurrent system.

A generation opened inside `ModelClient` while `MarketResearch` is running
therefore lands under the `research` step without `MarketResearch` knowing a
tracer exists. All twelve agent modules keep their current three
collaborators: model, search, store.

The price of this is one level of resolution: the cheap→strong split *inside*
Market Research and Competitor is not a pair of named spans, and is read
instead off the `tier` on each generation. That is a flatter view of the same
fact. Threading a tracer through every agent to recover the named spans is a
constructor argument and a span block in twelve modules plus their tests, and
buys detail that the tier tag mostly already carries — it is worth doing later
for a specific agent if a specific question needs it, and not before.

---

## 6. Configuration

Three optional variables, added to `_VARIABLES` and `Settings` in `config.py`:

| Variable | Notes |
|---|---|
| `LANGFUSE_PUBLIC_KEY` | secret, `repr=False` |
| `LANGFUSE_SECRET_KEY` | secret, `repr=False` |
| `LANGFUSE_HOST` | defaults to `http://localhost:3000` |

They are **not** in `_REQUIRED` and appear in no command's `require(...)` call.
This follows the argument `config.py` already makes: a command demands only
what its work actually needs, and refusing to research an idea because the
trace server was not configured would be a demand the work does not justify.
Absent tracing is a valid state, not a misconfiguration.

`build_tracer(settings)` in `cli.py` returns a `LangfuseTracer` when both keys
are present and a `NullTracer` otherwise, and joins `build_store`,
`build_model` and `build_search` in `build_parts`.

**Dependency.** `langfuse>=4` goes in `[project.optional-dependencies]` under
`observability`, not in the base dependencies. `telemetry/langfuse.py` turns
the resulting `ImportError` into a message naming the extra. This is what keeps
tiers 1–3 free of the SDK by construction rather than by everyone remembering
to keep them that way.

---

## 7. Failure behaviour

**Observability never takes down a run.** The adapter guards every call into
the SDK. The first failure writes one line to stderr —
`telemetry disabled: <reason>` — and latches the adapter to no-op for the rest
of the process. It never retries and it never raises.

This matters more here than it would against a hosted service, because the
stack is self-hosted and six containers deep: it will be down sometimes, and
losing a research run because ClickHouse did not come up would be an absurd
trade. One line of warning, once, and the run proceeds untraced.

`flush()` runs in a `finally` at the end of each CLI command. The process is
short-lived and the SDK buffers in the background, so an unflushed exit loses
the trace it just wrote.

---

## 8. Infrastructure

A second compose file, not six more services in the existing one.

- `docker-compose.yml` — unchanged: pgvector on 5434, which is what the
  `db`-marked tests need.
- `docker-compose.langfuse.yml` — `langfuse/langfuse:4`,
  `langfuse/langfuse-worker:4`, `clickhouse/clickhouse-server:25.12`, `minio`,
  `redis:7`, `postgres:17`. Web UI on 3000, MinIO on 9090, its own Postgres
  bound to `127.0.0.1:5432` — no collision with 5434.

Kept separate because the everyday `docker compose up -d` exists to give the
db tests a database. Folding the trace stack into it would mean every db test
run also boots ClickHouse, Redis, MinIO and two application containers, which
is a tax on the common case to serve the occasional one.

The upstream file marks its secrets `CHANGEME`. They get dev-local values with
a comment stating they must change if the stack is ever reachable beyond
localhost.

**Every internal value is written literally, not as `${VAR:-default}`.** This
is a deliberate departure from upstream and it is not cosmetic. Compose
substitutes variables from the project's `.env`, and this repo's `.env` defines
`DATABASE_URL` as the founder pgvector database — so upstream's
`${DATABASE_URL:-postgresql://postgres:postgres@postgres:5432/postgres}` would
have pointed Langfuse's own metadata store at our application database. The
same trap sits on `POSTGRES_USER`, `POSTGRES_PASSWORD` and `POSTGRES_DB`.
Literals cannot collide with anything. `docker compose -f
docker-compose.langfuse.yml config` is the check: `DATABASE_URL` must resolve
to Langfuse's Postgres, never to port 5434.

---

## 9. Testing

A `RecordingTracer` double in `tests/conftest.py` captures
`(kind, name, metadata, output)` and nesting depth. Everything below is tier 1
— no network, no secrets, no SDK.

| Test | Asserts |
|---|---|
| `tier1/test_telemetry.py` | The `NullTracer` contract: every method usable as a context manager, `update()` accepts anything, nothing raises. |
| `tier1/test_model_client.py` | One `structured()` call emits one generation carrying model id, tier, lane and schema name. |
| | A schema violation emits two generations, the second marked `retry: schema`. |
| | A truncated reply emits two, the second marked `retry: truncated`. |
| | A `ModelError` still propagates — tracing does not swallow failures. |
| `tier1/test_pipeline.py` | An idea run emits the expected step names, in order, nested under one run span. |
| `tier1/test_session.py`, `tier1/test_scheduled.py` | The same for a research session and a scout sweep, including what each files itself under. |
| `tier2/test_search_tool.py` | A search is a step carrying the query and the result count — and never the key. |
| `tier1/test_cli_specialists.py` | A command flushes on the way out, including when it failed. |
| `tier1/test_telemetry.py` | **The guard tests:** a backend that raises at every call still lets the caller finish; the failure is reported once and the backend is not called again. |

**The guard lives in the adapter, not at the call sites.** An earlier draft of
this section proposed a generic broken-tracer double and a test that
``IdeaRun.run()`` survives it. That would have pushed a try/except into every
call site to defend against a failure mode only one implementation can have.
The adapter is where the SDK is touched, so it is where the guard belongs, and
the double is an exploding *backend* rather than an exploding tracer.

The backend client is injected exactly as litellm is injected into
``ModelClient``, so the mapping and the failure behaviour are tested with no
SDK installed and nothing on the network. There is no live Langfuse test: the
double covers the span tree, which is the part we author, and the wire protocol
is the vendor's.

---

## 10. Changes to the main spec

- **Section 2, stack table** — an Observability row: Langfuse, self-hosted,
  "one trace per run; token volume per tier measured rather than forecast".
- **Section 2** — a new *Observability* subsection stating the port rule in
  section 2 above, placed after *Provider agnosticism*, which it mirrors.
- **Section 8, cost drift** — the mitigation currently reads "cost surfaced in
  CLI output". Amended to name per-run token counts per tier, and to say
  plainly that dollar cost waits on real prices for the muse-spark models.

---

## 11. Open questions

1. **Retention.** ClickHouse will hold every prompt and completion this system
   ever sends, including founder profiles and unreleased ideas. Self-hosting
   answers where that data sits; it does not answer how long it should sit
   there. Deferred, but worth a decision before the stack runs for months.
2. **Meta pricing.** Whether per-token prices for the muse-spark models are
   published anywhere. If they are, section 4's blank cost field closes with a
   one-mapping change.

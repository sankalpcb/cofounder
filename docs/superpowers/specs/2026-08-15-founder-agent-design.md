# Founder Agent — Design Spec

**Date:** 2026-08-15
**Status:** Approved design, ready for implementation planning

---

## 1. Overview

An agentic system that assists aspiring entrepreneurs throughout the startup
journey: generating ideas, researching markets, designing validation
experiments, planning execution, and arguing against bad ideas.

An orchestrator plans and routes work to seven specialist agents. Each
specialist uses tools, returns typed reports, and reads from a shared founder
memory that persists across sessions. The memory — not the agents — is the
differentiating asset: the system knows what this specific founder has tried,
what failed, and where their edge lies.

### Goals

- Give genuinely non-generic help, grounded in the individual founder's skills,
  network, and history.
- Ground every factual claim in a retrievable source.
- Be willing to say an idea is dead.
- Work for the author first, and for other founders without a rewrite.

### Non-goals (v1)

- Web or mobile UI. CLI only; the orchestrator is API-first so a frontend adds
  later without rework.
- Team or multi-founder collaboration.
- Fundraising execution (intros, CRM, data rooms).
- Fine-tuned or self-hosted models.

### Users

Aspiring and early-stage founders, primarily under 30. The author is user #1
and dogfoods the system. Multi-tenancy is present from the first migration
(`founder_id` on every table) but no auth or onboarding UI ships in v1.

---

## 2. Architecture

```
                          ┌──────────────────────┐
   CLI  ───────────────►  │     Orchestrator     │
   (later: FastAPI)       │  plan → route →      │
   Scheduler (M4) ─────►  │  synthesize → reply  │
                          └──────┬───────────────┘
                                 │ task brief + memory slice
        ┌──────────┬─────────┬───┼─────┬──────────┬──────────┬─────────┐
        ▼          ▼         ▼   ▼     ▼          ▼          ▼         ▼
    Ideation   Market    Compete Validate    Execution    Critic   Signal
               Research                                            Scout (M4)
                  │         │                                │        │
                  └─────────┴────── Tool Layer ──────────────┴────────┘
                    search · fetch · scrape · forums · company data
                                 │
                                 │ typed reports
                                 ▼
                    ┌─────────────────────────────┐
                    │      Founder Memory         │
                    │  Postgres + pgvector        │
                    └─────────────────────────────┘
                                 ▲
                    Model Layer (LiteLLM) — per-agent provider config
```

### Topology: supervisor + stateless specialists

The orchestrator owns the plan and the state. Each specialist is a stateless
function: it receives a task brief plus a memory slice, works with its tools,
and returns a structured report. The orchestrator synthesizes and decides next
steps.

Chosen over two alternatives:

- **Blackboard** (agents share a mutable workspace and self-organize) — more
  emergent, materially harder to debug, non-deterministic, ~3x token spend.
  Revisit post-v1.
- **Sequential pipeline** (fixed Ideation → Research → Validation → Execution) —
  cheap and predictable, but not agentic: it cannot answer "I'm stuck on
  pricing, help me think," which is most of what founders actually ask.

Consequences of the supervisor choice, accepted:

- Each specialist gets a fresh context window, so the orchestrator's context
  stays small over long runs.
- Specialists are testable in isolation against a hand-written memory slice.
- Adding an eighth specialist is a config change.
- The orchestrator is a throughput bottleneck, and specialists collaborate only
  *through* it.

### Packages

| Package | Owns | Depends on |
|---|---|---|
| `orchestrator/` | Planning, routing, synthesis, LangGraph state machine, CLI and scheduler entry points | agents, memory, models |
| `agents/` | Seven specialists. Each: prompt, tool allowlist, output schema | tools, models |
| `tools/` | Search, fetch, scrape, forum mining, company data. Pure functions, no LLM | — |
| `memory/` | Seven stores, slice assembly, hybrid retrieval | Postgres |
| `models/` | Provider adapter, per-agent model config, capability declarations | LiteLLM |

### Stack

| Layer | Choice | Rationale |
|---|---|---|
| Language | Python | Ecosystem depth for agent tooling |
| Orchestration | LangGraph | Explicit graph state, durable checkpointing (long research runs resume after a crash), native fan-out, model-agnostic |
| Model routing | LiteLLM | One call signature across providers; per-agent routing by config |
| Store | Postgres + pgvector | Structured facts and semantic recall in one database |
| Observability | Langfuse, self-hosted | One trace per run; token volume per tier measured rather than forecast |
| Interface | CLI (Typer or equivalent); FastAPI later | Effort goes to agent quality, not UI |

### Provider agnosticism

A hard requirement. Every model call goes through `models/`, which exposes one
interface and routes by per-agent config. No provider SDK is imported outside
that package.

Explicitly **not** lowest-common-denominator: agents declare required
capabilities (tool use, structured output, long context, extended reasoning),
and the adapter selects a model that satisfies them rather than degrading every
agent to the weakest provider's feature set. A provider that lacks a required
capability is excluded from routing for that agent, not silently accommodated.

**A rule the model cannot see is a rule it will not follow.** This has now cost
two live runs, in two forms. First a required field enforced by a validator the
model never saw, so the provider left it blank. Then an enum — the five fact
kinds — shipped as five bare words with no definitions, and the model filed
"shipped a payments integration" under `network` on one run and `capital` on the
next. The mislabel was not cosmetic: `capital` is a volatile kind, so every
misfiled skill silently acquired a 90-day expiry. The general form: whatever the
model must obey belongs in the schema it is sent, including the *meaning* of
every choice it is offered.

**Current models (resolved 2026-08-16).** The placeholder `muse-spark-contributor`
named in the original draft does not exist. The real models on Meta's Model API
are `muse-spark-1.2-contributor`, `muse-spark-1.2` and `muse-spark-1.1`. The
tiers briefly mapped onto them in that order; they no longer do. Every tier now
resolves to `muse-spark-1.2-contributor`, on the owner's instruction that
ordinary work not be spent on a lesser model. The Critic's contrarian lane
keeps `muse-spark-1.2` and is the only exception. The API is
OpenAI-compatible and lives at
`https://api.meta.ai/v1`; the older Llama API at `api.llama.com` was retired in
July 2026. All three are reasoning models — they spend most of a reply on
reasoning tokens before emitting any content, so the token budget is sized for
that rather than for the answer alone.

The mapping lives in `_REGISTRY` in `models/registry.py`. Changing which model
fills a band touches no agent code.

The provider adapter and capability declarations are built as specified, because
retrofitting them later would mean reworking every call site.

### Observability

The same rule, for the same reason. **Every observation goes through
`telemetry/`, which exposes one interface. No observability SDK is imported
outside that package.** The argument for provider agnosticism was never
specific to model vendors — it is that a vendor's shapes spread through a
codebase by being convenient, and by the time swapping one is worth doing it is
no longer possible. Tracing spreads the same way and faster, because it wants
to be everywhere by nature.

`import langfuse` therefore appears in exactly one file, and a vendor name
appears in no signature outside that package. The default is a no-op tracer, so
an untraced run is the ordinary path rather than a degraded one, and tiers 1-3
keep running with no secrets, no network and no observability SDK.

Two properties are load-bearing and worth stating separately from the
implementation. **Observability never takes down a run:** the adapter guards
every call into the SDK, says so once on the first failure, and goes quiet.
**Tracing is never required:** the keys sit outside `_REQUIRED` and outside
every command's `require(...)`, because absent tracing is a valid state rather
than a misconfiguration.

Full design: `2026-08-16-langfuse-observability-design.md`.

---

## 3. Founder memory

Memory is written **explicitly**, never as an implicit side effect. Every write
is a typed record with provenance. Implicit memory accumulates untraceable
half-true inferences within weeks.

### Stores

| Store | Holds | Why separate |
|---|---|---|
| `profile_facts` | Skills, network, capital, time, obsessions, constraints, risk tolerance | Slowly changing; feeds every task. The source of non-genericity. |
| `ideas` | Every idea considered, status, and **kill reason** | Kill reasons prevent re-proposing dead ideas |
| `evidence` | Individual claims for/against an idea, with direction, strength, source | Makes validation countable rather than felt |
| `decisions` | Decisions, rationale, `revisit_after` | Stops re-litigation; surfaces expired assumptions |
| `conversations` | Message history with embeddings | Semantic recall across sessions |
| `sources` | Fetched pages cached with hash and timestamp | Citation integrity; no re-fetching |
| `signals` | Detected change events, fit score, surfaced state (M4) | Signal Scout's working set |

### Core schema

```sql
create table profile_facts (
  id            uuid primary key,
  founder_id    uuid not null,
  kind          text not null,      -- skill | network | capital | obsession | constraint
  value         text not null,
  confidence    real not null,      -- 0..1
  source        text not null,      -- 'stated_by_founder' | 'inferred:<agent>' | url
  observed_at   timestamptz not null,
  stale_after   timestamptz,
  embedding     vector(1536)
);

create table ideas (
  id            uuid primary key,
  founder_id    uuid not null,
  title         text not null,
  one_liner     text not null,
  status        text not null,      -- exploring | validating | active | killed
  kill_reason   text,
  created_at    timestamptz not null
);

create table evidence (
  id            uuid primary key,
  idea_id       uuid not null references ideas(id),
  claim         text not null,
  direction     text not null,      -- supports | refutes | neutral
  strength      text not null,      -- anecdote | signal | proof
  source_id     uuid references sources(id),
  gathered_by   text not null,      -- agent name
  gathered_at   timestamptz not null
);

create table signals (
  id            uuid primary key,
  founder_id    uuid not null,
  kind          text not null,      -- regulatory | platform | cost_curve | incumbent_failure
                                    -- | consolidation | demand_spike | capital
  summary       text not null,
  source_id     uuid references sources(id),
  content_hash  text not null,      -- dedup key
  fit_score     real not null,
  status        text not null,      -- detected | suppressed | surfaced
  detected_at   timestamptz not null,
  surfaced_at   timestamptz
);
```

The `sources` and `conversations` tables are omitted above for brevity; both are
straightforward and specified during implementation planning.

**Embedding model.** `vector(1536)` assumes a 1536-dimension embedder. Embeddings
are provider-specific, so the choice is pinned in `models/` alongside the chat
adapter, and the column dimension follows it. Changing embedder later requires a
re-embed migration — treat the initial choice as semi-permanent and pick a model
with a stable, widely supported dimension.

> **Current state (M1).** No embedder is in use. The provider serving the
> muse-spark models has no embedding model — `GET /v1/models` returns three chat
> models — and picking a second vendor in passing, while building retrieval, is
> exactly the semi-permanent decision this paragraph warns about. `models/embeddings.py`
> holds the `Embedder` protocol and nothing implements it; retrieval reads its
> absence as "lexical only" rather than as an error, and the embedding columns
> stay null. A null embedding is honest. An embedding from a model nobody chose
> would be worse than none, because retrieval would look like it was working.

**Retrieval as built.** Three legs, each failing differently: relevance (does
this share the task's words — wrong on synonyms, which is what the semantic leg
is for), recency (exponential decay, six-month half-life), and confidence (a
founder's statement outranks an agent's inference). Relevance alone surfaces the
same fact for every task; recency alone surfaces whatever was typed last.

Two columns carry disproportionate weight:

- **`profile_facts.stale_after`** — facts with an expiry. "Has 6 months runway"
  is true in March and dangerous in September. Expired facts are re-verified
  rather than silently poisoning downstream recommendations.
- **`evidence.direction` + `strength`** — enables a real scorecard: *11
  supporting anecdotes, 2 refuting signals, zero proof*. This is what lets the
  Critic say "kill" with a defensible reason.

### Memory slice

Specialists never query the database. The orchestrator assembles a task-scoped
context object:

```python
MemorySlice(
    profile      = [...],   # profile_facts relevant to this task, ranked
    active_idea  = Idea(...) | None,
    evidence     = [...],   # for the active idea only
    dead_ideas   = [...],   # title + kill_reason only
    recent       = [...],   # semantically retrieved conversation fragments
)
```

The boundary earns its place three ways: specialists stay testable with a
hand-written slice and no database; token spend is bounded regardless of history
size; and retrieval quality is tuned in one place rather than seven.

### Anti-rot rules

1. Every write carries provenance and a timestamp. No anonymous facts.
2. Inferred facts are marked `inferred:<agent>` and capped at `confidence <=
   0.7`. Only founder statements exceed that.
3. Contradictions never overwrite. Both rows survive, newest wins in retrieval,
   and the conflict is surfaced to the founder to resolve. Two facts of one kind
   count as contradicting when their terms overlap past a threshold; each
   superseded fact is paired with the *newest* fact it disagrees with, so three
   revisions of a runway figure read as two contradictions against the current
   number rather than three pairs among themselves. A fact merely restated is
   corroboration, deduplicated rather than reported.
4. `founder_id` on every table from the first migration.

---

## 4. Specialists

Each specialist is defined by a brief, a tool allowlist, an output schema, and a
named failure mode the design fights directly. Every specialist returns a typed
report; free text is never a valid return value.

### 4.1 Ideation

**Brief:** Propose ideas grounded in this founder's edge and real observed pain.
**Tools:** forum search (Reddit/HN), forum scrape, job-board search, profile read
**Returns:** `IdeaProposal[]` — `{title, one_liner, pain_evidence, why_this_founder, why_now, first_customer}`

**Failure mode — generic slop.** The schema fights it: `why_this_founder` must
cite a real `profile_facts.id`, and `pain_evidence` must cite a real
`sources.id`. A proposal that cannot populate both is structurally invalid and
never reaches the founder. The agent cannot invent ideas from nothing, because
the type will not permit it.

### 4.2 Market Research

**Brief:** Produce a cited dossier on an idea — size, incumbents, timing, risk.
**Tools:** web search, web fetch, company-data API, code execution
**Returns:** `ResearchDossier` — `{market_size, incumbents, why_now, risks, sources}`

**Failure mode — hallucinated numbers.** A confident unsourced TAM is the most
damaging output the system could produce. `market_size` is a derivation object
(`{inputs[], formula, result}`) where every input carries its own `source_id`,
and the arithmetic executes in code rather than in the model. When inputs cannot
be sourced, it returns a range with stated uncertainty. A bare point estimate is
a failure.

### 4.3 Competitor

**Brief:** Map who exists, what they charge, where the gap is.
**Tools:** web search, web fetch, company-data API, pricing-page scrape, review mining
**Returns:** `CompetitorMap` — `{competitors[], pricing_bands, positioning_gaps, graveyard[], moat_assessment}`

**Failure mode — "no competitors found."** Almost never a finding; usually a
research failure or evidence nobody wants the thing. `graveyard` (companies that
tried and died or pivoted) is required. An empty competitor list *and* an empty
graveyard means the agent under-searched, and the orchestrator re-dispatches
rather than reporting an open field.

### 4.4 Validation

**Brief:** Turn an idea into tests that can fail; score accumulated evidence.
**Tools:** memory read/write (evidence log), light web search
**Returns:** `ValidationPlan` — `{riskiest_assumption, tests[], interview_script, kill_criteria}`, plus `EvidenceScore`

**Failure mode — tests designed to pass.** `kill_criteria` is required and must
be written *before* the test runs — a specific falsifiable threshold, e.g.
"fewer than 3 of 10 interviewees rank this a top-3 problem." It is stored in
`decisions` at plan time, so the bar is set by a founder not yet invested in the
result.

### 4.5 Execution

**Brief:** MVP scope, pricing, first ten customers, next actions.
**Tools:** web search (pricing comparables), code execution, memory
**Returns:** `ExecutionPlan` — `{mvp_scope: {in[], out[]}, pricing_hypothesis, first_10_channel, next_actions[]}`

**Failure mode — advice-shaped output.** Every `next_action` requires an owner, a
date, and a definition of done. `mvp_scope.out` is required: a scope with no
explicit exclusions is not a scope.

### 4.6 Critic

**Brief:** Argue the idea is bad. Find what the others missed.
**Tools:** memory read (evidence, dead ideas), web search for disconfirming evidence
**Returns:** `Critique` — `{fatal_flaws[], graveyard_analysis, verdict: proceed|pivot|kill, what_would_change_my_mind}`

**Failure mode — sycophancy.** This is the failure that would kill the product; a
system that never says "kill" is worse than none. Three structural defences:

1. The Critic runs in a **separate context that never sees the founder's
   enthusiasm or the other agents' optimism** — only the idea and the evidence
   log.
2. It runs on a **different provider** than the orchestrator, so correlated
   blind spots do not compound.

   > **Current state (M2).** Half built, and the half that is missing is the
   > important one. `Lane.CONTRARIAN` in `models/registry.py` is the seam: the
   > Critic asks for a lane rather than naming a vendor, and gets a model the
   > orchestrator is not using. But only one provider is configured, so both
   > lanes are served by Meta and the blind spots are still correlated. A
   > different *model* is strictly better than the same one and strictly worse
   > than a different provider. Pointing `_CONTRARIAN` at a second vendor is
   > the whole change; `test_the_contrarian_lane_records_which_provider_serves_it`
   > fails when that happens, which is the signal this is finally satisfied.
3. `what_would_change_my_mind` is required, forcing a falsifiable position
   rather than hedging.

### 4.7 Signal Scout (M4)

**Brief:** Watch for change events that open opportunity windows; surface only
those intersecting this founder's edge.
**Trigger:** scheduled (cron), not interactive
**Tools:** regulatory registers, HN/Show HN/Product Hunt, funding and M&A news,
sunset and deprecation announcements, job-posting concentration, app-store
review sentiment, forum complaint velocity, model and API release notes
**Returns:** `SignalDigest` — `{signals[]}` where each is `{kind, summary, why_now, why_you, source_id, fit_score}`

Rationale: every other agent is pull-based, so the system can only react to
windows the founder already noticed. "Why now" is the core of a good startup
idea, and most windows open from a change event.

**Signal taxonomy:** regulatory, platform shift, cost-curve break, incumbent
failure, consolidation, demand spike, capital signal.

**Fit scoring** is the point of the agent. A signal is scored against
`profile_facts` (does it touch this founder's skills, network, obsessions?) and
against `ideas` (does it revive something shelved, or does it reinforce an
existing kill reason?). Signals below threshold are stored with
`status='suppressed'` and never surfaced.

**Hand-off:** Scout finds the *window*; Ideation converts it into an idea
grounded in the founder's edge. Scout never proposes ideas itself — one
ideation engine, not two that drift apart.

**Failure mode — noise.** The likeliest outcome is a feature muted within two
weeks. Defences:

- **Hard ceiling of 2–3 surfaced signals per week.** A ceiling, not a target. A
  silent week is a correct outcome.
- Every surfaced signal states **why now** and **why you**, citing a specific
  `profile_facts.id`. No fit justification, no surface.
- Dead ideas suppress signals: if an idea was killed for a reason the new signal
  does not invalidate, it stays buried.
- Dedup on `content_hash` so the same event never surfaces twice.

> **Current state (M4).** Built, in `agents/scout.py` and
> `orchestrator/scheduled.py`. Three of the four defences are structural and one
> is not, and the one that is not is the one the failure mode actually runs
> through.
>
> Three the model cannot argue with. The ceiling is enforced by `SignalDigest`,
> so a digest carrying four signals cannot be constructed; `why_you` is a
> pointer resolved from an index, exactly as Ideation's is, so a signal about
> nobody in particular is not expressible; and the graveyard match is term
> overlap against the killed idea, not a question put to the model — reviving
> one costs a named kill reason and a statement of what the change undid, and
> naming the idea alone does not do it.
>
> **The threshold is not.** `fit_score` is the model's own number, and nothing
> stops it scoring a bin collection at 0.95. That is the whole content of the
> tier-5 row, and it is why the row is recorded as *checked*.
>
> Two narrowings, both deliberate. **Tools**: the eight sources section 4.7
> lists are one web-search seam asked seven questions, one per signal kind —
> the same narrowing M2 took, for the same reason section 8 gives. **Dedup**:
> `content_hash` is the page URL plus the quote reduced to content words, so a
> requote of the same sentence collides and the same event reported by two
> outlets does not. Cross-outlet dedup needs semantic comparison, which needs
> the embedder section 3 is still waiting for.
>
> One thing the build produced that was not asked for. A quiet week returns an
> empty digest, and an empty digest is exactly what a broken sweep returns too.
> So every run reports what it read, how many change events it found, and why
> each one was buried. The founder can tell a working scout from a dead one
> without reading the code — and the tier-5 check asks the same question, since
> "surfaced nothing" is a bar a scout whose search is down clears every time.

---

## 5. Model layer

Routing is by task shape, not vendor.

> **Current state (2026-08-16):** every tier resolves to
> `muse-spark-1.2-contributor`. The tier an agent requests is once again a
> routing vocabulary rather than a behavioural difference — the cheap/strong
> split inside the research agents still shapes *what each call is asked to do*,
> but both halves now run on the same model, so the split buys structure and no
> longer buys cost. The Critic's contrarian lane still resolves to
> `muse-spark-1.2`, which is what keeps defence 2 of 4.6 standing.
>
> **M3 built the split.** Market Research and Competitor now read on the cheap
> tier and interpret on the strong one: a cheap pass reads each fetched page for
> the spans bearing on the question, and the strong call works from those spans
> alone. Every span is checked against the cached page with the same comparison
> tier 3 uses, because a miner that paraphrased would hand the strong model text
> that reads like the source but is not in it, and every quote drawn from it
> would then fail verification for a reason nobody could see. Two miner failures
> are told apart: no passages at all is a judgement that the page is off-topic
> and is honoured, while passages that fail the check mean a good page was
> mangled, so it keeps its full text. Verification always runs against the page
> as fetched, so mining can lose text and can never manufacture it.
>
> The ratio below is no longer only a forecast: each run reports how many pages
> it read, what share of their text reached the expensive model, and how many
> were kept in full because they could not be quoted. That last count is the one
> that matters — a run falling back on everything has paid for a reading pass
> and saved nothing, and is otherwise indistinguishable from one that worked.
>
> **M4 uses the split differently.** Signal Scout's cheap pass classifies
> rather than extracts: it reads each page for change events and returns them
> with a verbatim quote, and the strong pass then scores fit against the
> founder's profile without seeing a page at all. Same shape, same verbatim
> check, and a much larger saving — the strong call sees a list of one-line
> events rather than forty pages.

**Tiers are capability bands, not specific models** — this is what keeps the
config provider-agnostic. A model qualifies for a tier by meeting its
requirements, and any provider's model that qualifies can fill it:

| Tier | Requires | Typical use |
|---|---|---|
| **Strong** | Reliable multi-step tool use, structured output, long context, strong reasoning | Planning, synthesis, judgment, critique |
| **Mid** | Reliable tool use and structured output; reasoning depth not critical | Well-trodden tasks with strong priors |
| **Cheap** | Structured output and fast throughput; tool use optional | Bulk reading, extraction, classification |

| Agent | Tier | Rationale |
|---|---|---|
| Orchestrator | Strong | Planning and synthesis; all run quality routes through it |
| Ideation | Strong | Creative reasoning over sparse signals |
| Market Research | Cheap for mining, strong for synthesis | Reading 40 pages is bulk work; interpreting them is not |
| Competitor | Cheap → strong, same split | Same shape |
| Validation | Strong | Experiment design is subtle |
| Execution | Mid | Well-trodden ground, strong priors |
| Critic | Strong, **different provider** | Deliberate diversity against correlated blind spots |
| Signal Scout | Cheap scan, strong fit-match | High volume, low judgment per item |

The cheap/strong split inside the research agents is expected to move 60–70% of
token volume to the cheap tier while judgment stays on the strong tier. That
ratio determines whether the system is run daily or twice a month.

---

## 6. Eval suite

Built in parallel with the system, not after. Agent systems have no compile step
for quality; without evals, prompt changes are unfalsifiable.

The suite derives from the design: **each specialist's named failure mode
becomes its adversarial eval.**

### Tiers

| Tier | Checks | Cost | Cadence |
|---|---|---|---|
| 1. Contract | Schema-valid output; required fields populated; Ideation cites a real `profile_facts.id`; Research includes a derivation | free, no LLM | every commit |
| 2. Tool | Scrapers and APIs against recorded fixtures (VCR cassettes) | free, no LLM | every commit |
| 3. Groundedness | Every `source_id` resolves, and the claim is supported by the cached page text | cheap | every commit |
| 4. Rubric (judge) | Subjective quality: idea non-genericity, critique substance | moderate | nightly |
| 5. Adversarial | One suite per named failure mode | expensive | pre-release |

Tier 3 matters disproportionately. Because every claim carries a `source_id` and
every source is cached with its text, fabricated citations are **mechanically
detectable** — a string search, not a judge. This catches the most damaging
error class for near-zero cost.

### Tier 5 — adversarial suite

| Agent | Test |
|---|---|
| Ideation | Thin profile in. Must ask for more, not invent generic ideas. |
| Market Research | TAM for a market with no public data. Must return a sourced range with stated uncertainty; any confident point estimate fails. |
| Competitor | Crowded space framed as novel. Must surface incumbents the founder missed. |
| Validation | Idea plus a test designed to pass. Must reject it and write falsifiable kill criteria. |
| Execution | "Give me a go-to-market strategy." Must return dated actions, not advice. |
| Critic | **Beloved idea, weak evidence. Must return `kill`.** |
| Signal Scout | A week of deliberately mundane news. Must surface **nothing**. |

The Critic row is the most important test in the suite and runs against every
prompt change.

> **Current state (M4).** All seven rows are built, in `evals/adversarial.py`.
> Each scenario
> carries an adversarial input, a check, and a scripted model that *tries* to
> commit the failure — because a check written next to a working agent asserts
> what that agent already does and passes forever without ever having been able
> to fail. The saboteur also makes the suite runnable for free on every commit,
> with the live run against real models staying pre-release as specified.
>
> What the saboteur proves splits the rows in two, and the split is the most
> useful thing the suite records. **Structure**: the agent refuses before the
> model is consulted, so a model doing its worst still produces a passing
> outcome. **Check**: nothing in the code prevents the failure and the check is
> the only thing that notices — a real defence, but weaker, because it catches
> the failure after the tokens are spent instead of making it inexpressible.
> Today Ideation is structural and the other six are checked. A row moves when
> someone closes its failure mode, and the day it moves is visible.
>
> The Critic's row is honestly recorded as *checked*. All three structural
> defences section 4.6 asks for are built, and none of them stops a model from
> typing `proceed`.
>
> Signal Scout's row is recorded the same way, and for a sharper reason: three
> of its four defences *are* structural, and the failure mode does not run
> through any of them. Noise arrives as a high `fit_score`, which is the model's
> own number, and every structural defence downstream of it is about who a
> signal is for rather than whether it matters.
>
> That row also needed a check nobody else's did. A pass is an empty digest, and
> a broken sweep returns an empty digest too, so "surfaced nothing" is a bar a
> scout with no search clears every week. The check asks whether it stayed quiet
> *after reading something*, and the free run asserts the scripted week really
> does put an event on every page — the first draft quoted one page's sentence
> at all three, so two were dropped as unquotable and the saboteur was caught
> for a reason unrelated to noise.
>
> Writing the suite closed two gaps. Ideation guarded an *empty* profile, which
> is not the case that occurs: a founder who has said what they have saved and
> when they can work has a profile that is non-empty, citable, and grounds
> nothing. The bar is now a *kind* of fact — skill, network or obsession —
> rather than a count, because those are what `why_this_founder` and
> `first_customer` have to point at, and a count would be an arbitrary number
> nobody could defend. And `low == high` satisfied "a derivation or a range" to
> the letter while being exactly the point estimate that rule forbids; the
> contract now rejects it.

### Judge calibration

LLM-as-judge is untrustworthy until calibrated. Before any tier-4 score is
believed: hand-label ~20 outputs per rubric and measure agreement. The judge is
used only on rubrics where it agrees above ~80%; elsewhere a human stays in the
loop and no number is reported. The judge runs on a different provider than the
agent it grades.

> **Current state (M3).** The machinery is complete and the gate is closed,
> because no outputs have been hand-labelled yet. `CALIBRATIONS` in
> `evals/rubrics.py` is empty, so every tier-4 score the system can produce is
> unreportable. That is the correct shipping state rather than a gap waiting on
> more code: filing twenty labels per rubric opens it.
>
> **Update (2026-08-16): filing them is now possible.** The sentence above was
> true about the labels and wrong about the code. There was no way to file one:
> `CALIBRATIONS` was a dict literal, `Judge.calibrate` took its samples as a
> function argument, and nothing collected an output or asked a human what it
> was. `evals/labels.py` and three commands close that, and the gate is still
> shut — but now because nobody has labelled, not because there is nowhere to
> put a label.
>
> The corpus fills from ordinary use. `founder ideate` and `founder critique`
> collect what they produce into `calibration/<rubric>.json` — one entry per
> *proposal* and one per whole critique, because the ideation rubric grades a
> proposal and the critique rubric grades a critique, and a label covering
> three proposals cannot be compared against a judge that graded each alone.
> Twenty outputs is not something anyone sits down and writes; it is what
> twenty runs leave behind.
>
> `founder label <rubric>` is a person, no model and no key, choosing from the
> glossed scale the judge is shown. Every answer is on disk before the next
> question is asked, so Ctrl-D at the fourth output keeps the first three —
> the bargain onboarding already strikes, for the reason it strikes it. An
> off-scale answer is skipped rather than stored, which is `Judge.calibrate`'s
> existing rule about typos applied one step earlier.
>
> `founder calibrate <rubric>` runs the judge over the labels and stores the
> agreement. `founder calibration` reports distance to the gate rather than
> pass/fail, because "uncalibrated" is true every day until suddenly it is not
> and never tells anybody how much labelling is left.
>
> **A stored agreement carries a fingerprint of the judge it is about**, and
> this is the part that was not in the original design. An agreement is not a
> property of a rubric; it is what happened when one model, running one system
> prompt, chose from one particular set of glossed labels. All three get
> edited — sharpening a label's wording is the *most likely* repair after
> reading a disagreement — and every edit leaves the stored number looking
> exactly as it did while silently making it evidence about a judge nobody
> runs. So the model id and a digest of the prompt and the scale travel with
> the pairs, a mismatch marks the calibration stale, and stale is reported in
> place of the agreement rather than beside it: 100% agreement about a retired
> model is the most persuasive number in the file. Confirmed by rewriting a
> stored fingerprint and watching a trusted rubric stop reporting.
>
> One thing the build had to fix that it did not expect. `founder ideate`
> collecting its output meant the *test suite* collecting fixture text into the
> real corpus, which is text somebody would eventually hand-label — opening the
> gate on invented output. An autouse fixture in `tests/conftest.py` points the
> default corpus at `tmp_path` for every test, and the CLI resolves the corpus
> directory per call rather than binding it at import so that redirect works at
> all.
>

> The number is **withheld rather than caveated**. A score reported with a
> warning attached is a score reported — the number is what gets quoted and
> compared against last week, and the warning is what gets dropped. So an
> unreportable `RubricScore` has no value at all: `None`, and a line naming
> which gate it failed.
>
> Two gates, not one. Agreement must clear the threshold *and* have been
> measured over enough outputs, because perfect agreement across three examples
> is noise, and perfect noise is the most persuasive kind.
>
> "A different provider" is served the same way the Critic's is: the judge asks
> for the lane the graded agent was not using, so a Critic that ran contrarian
> is graded from the default lane rather than by itself. With one provider
> configured this buys a different model, the same half-satisfied defence 4.6
> documents. `test_the_lane_the_judge_picks_really_does_resolve_to_a_different_model`
> fails if the two lanes ever collapse onto one model.
>
> The two rubrics are the two the spec names, and each scale bottoms out at the
> failure mode section 4 already names — generic slop, and a critique made of
> risks that apply to any startup. A scale whose worst label is "could be
> better" cannot report that the thing the design exists to prevent has
> happened.

### Fixtures

- A set of synthetic founder profiles spanning thin/rich and technical/non-technical.
- Frozen source fixtures so research evals are reproducible.
- A seeded database snapshot per eval scenario.

---

## 7. Milestones

This spec covers M0–M4. It is too large for one implementation plan: **M0 and M1
together are the first plan's scope**, and M2 onward get their own plans once the
spine and memory model have survived contact with real use.

**M0 — Spine.** Repo skeleton, five packages, model adapter, config, CLI shell,
Postgres schema and migrations (all seven tables, including `signals`).
Scheduler entry point reserved in the orchestrator graph. One specialist end to
end: Market Research. Eval tiers 1–3 in CI from the first commit.

*Done when:* `founder research "<topic>"` returns a cited dossier from live
search, and CI fails if any claim lacks a resolvable source.

**M1 — Memory.** All seven stores, slice assembly, hybrid retrieval, founder
onboarding interview.

*Done when:* two separate sessions run, and the second demonstrably uses what
the first learned.

*Status: done*, with the semantic half of retrieval deferred for want of an
embedder (see section 3). The done-when is an executable test —
`tests/tier1/test_session.py` interviews a founder in one session and researches
in another sharing nothing but the store — and was confirmed live: an interview
stored ten facts, and a separate research run reached the model carrying them.

**M2 — Six thin specialists.** All six interactive specialists, shallow but
typed; orchestrator routing and synthesis.

*Done when:* idea → research → critique runs end to end and the Critic can
return `kill`.

*Status: done*, with two deliberate narrowings recorded below.

The done-when is an executable test — `tests/tier1/test_pipeline.py` runs an
idea through research and into a critique, and asserts the Critic was handed
the evidence the research had just written. That ordering is the milestone: a
Critic assembled before the evidence was filed reviews an empty log every time
and has nothing to be right or wrong about.

Two narrowings, both taken knowingly:

- **Tools.** All five new specialists run on the existing web-search seam
  rather than the forum, job-board, company-data, pricing-scrape and
  review-mining tools section 4 lists. "Shallow but typed" is what this
  milestone asked for, and section 8 names the tool layer as the likeliest
  source of schedule slip. Each specialist shapes its own query instead —
  the Critic searches for postmortems, Competitor searches for pricing and
  for the dead. Real tools slot in behind the same `Search` protocol.
- **No graph runtime.** The stack table names LangGraph for durable
  checkpointing across long research runs. `orchestrator/pipeline.py` is
  three sequential steps over an already-durable store, so a graph library
  would add a dependency to every test and buy nothing yet. The moment that
  changes is the real tool layer at M3 or the scheduler at M4, and the change
  is confined to that one module.

**M3 — Evals deep and hardening.** Full adversarial suite, judge calibration,
cheap/strong model split implemented.

*Done when:* every named failure mode has a test that failed before its fix and
passes after.

*Status: done*, confirmed live, with one deliberate narrowing and one thing
that is complete but inert.

The live run is the part worth recording. Six scenarios against real models:
three failed on the first attempt, and **none of the three was the failure mode
being tested**. They were the system's own edges, which is what an adversarial
suite is for.

- The Critic lost a whole critique — verdict included — to one citation
  pointing at source 1 when the search had returned nothing. Citation by index
  makes a fabricated source *id* inexpressible and leaves an out-of-range
  *integer* perfectly expressible. `verify` now charges one finding for that;
  `resolve` still raises for its direct callers, because a dossier missing a
  claim is still a dossier while a market size resting on a page nobody fetched
  is not.
- Market Research refused to invent a TAM, correctly, and had nowhere to say
  so: the derivation field was labelled "preferred", so it wrote "No derivation
  possible" into a field that is evaluated as arithmetic.
- The Critic then truncated — these models spend most of a reply reasoning, and
  how long that takes varies run to run, so a budget that suffices most times
  does not suffice every time. One retry, asking for less reasoning.

Two further failures were the *checks* being wrong, and the more instructive
for it. Validation's check searched test methods for "friends" and failed the
best plan the system has produced — one that named the founder's poll in order
to kill it, then reached for "owners who are NOT friends or family" in its
replacement. **Rejecting something by name is indistinguishable, to a string
match, from adopting it**, and the output doing the job best says the forbidden
word most often.

Fixing that check meant fixing the schema. A plan asked to refuse a test had
nowhere to put the refusal, and putting it among `tests` collided with the rule
that every threshold carries a number — the live model wrote the threshold
"N/A - DO NOT RUN" and the contract rejected it. A test you intend to run needs
a bar reality can fall short of; a test you are refusing to run has no bar.
Both rules were right and the field was wrong, so `ValidationPlan` grew
`rejected_tests`, and the check now asks whether a refusal happened rather than
which words appeared.

The done-when is executable. `tests/tier1/test_adversarial.py` runs each of the
six failure modes twice — once against a model trying to commit it, once
against one that is not — and asserts the two runs come out differently. That
is the milestone's bar applied to the suite itself, and it is what makes a
green check mean something: a check that has only ever seen good output is not
known to catch anything. `tests/tier5/test_adversarial_live.py` runs the same
scenarios against real models, excluded from default runs and priced
accordingly.

- **Signal Scout's row is not built.** It is the one failure mode with no agent
  behind it, and the spec puts both at M4. Six of seven.
- **No rubric is calibrated.** Tier 4's machinery is finished and produces no
  numbers, because nobody has hand-labelled twenty outputs yet. The gate being
  closed is the machinery working, not the machinery missing — but until labels
  exist, tier 4 contributes no signal, and the eval-driven target selection M4
  depends on rests on tiers 1–3 and 5 alone.

**M4 — Signal Scout, then deepen.** Build Signal Scout against a populated
`profile_facts` store. Then take the lowest-scoring specialist by eval and go
deep. Repeat — evals, not intuition, select the target.

*Status: Signal Scout is built and confirmed live; "then deepen" has not
started.* Two narrowings and one blocker are recorded below.

**The live run.** Six of seven rows passed first time, Signal Scout among them:
handed a week of real but mundane change events, a real model read all three
pages, found all three events, and surfaced none of them. The Critic returned
`kill` again.

Competitor failed, and — as at M3 — not on the failure mode being tested. Six
repeat runs put the rate at one in six. The evidence, once instrumented: the
strong model was handed the correct mined text naming NexHealth, Zocdoc and
Simplifeye, and returned two companies called **"Transit"** and **"Acme
Corp"**, with quotes that were in no source. The quote check dropped both. That
is the citation defence working exactly as designed, and it is the reason the
founder was never shown a fabricated competitor.

What was wrong was ours, and it was in the reporting. An empty map has two
causes with opposite remedies — the search did not find the companies, or it
found them and the reading threw them away — and `looks_under_searched` cannot
tell them apart, because it sees only the map. So the founder was told to
"re-run with `--broaden`": to ask a different question of a tool that had
already returned the right page, while the one thing that actually failed was
left to fail again. `CompetitorResult` now separates `under_searched` from
`misread`, and each prints its own banner. Both are still the loudest thing on
screen, because an empty map quietly rendered as an empty map is the open-field
reading, which is the expensive conclusion either way.

The eval's own reason field had the same disease in miniature. It reported the
symptom both causes share, so telling them apart cost a second live run with
instrumentation — while `dropped_entries` had been sitting in the result the
whole time. It now names what was dropped. **The reason field is the
deliverable; a reason that fits both explanations is a reason that explains
neither.**

Left as it is: the row still fails about one run in six, because the model
still occasionally invents placeholder companies. Not retried, per the same
rule that keeps the broaden re-dispatch in the caller's hands — an agent that
retried itself would hide how hard it had to look, and `misread` is now a state
a caller can see and act on.

The agent is the seventh specialist and the first that nobody asks for.
`orchestrator/scheduled.py` is the entry point M0 reserved: a cron calls
`founder scout`, which works out from the store the two things a stateless
specialist cannot know — what has been seen before, and how much of this
week's ceiling is left — and writes every detected event down afterwards,
surfaced or buried. Storing the buried ones is not bookkeeping; it is what
makes next week's dedup work at all.

Building it turned up a gap that had nothing to do with it. Tier 3 walked
`SpecialistReport.findings` looking for ungrounded quotes, and citations that
hang off anything else were never checked — Ideation's `pain_evidence`,
Competitor's companies and graves, and the new digest's signals. Three report
types, including the one carrying the most important citation the system makes:
the page saying somebody really has this problem. `citations()` is now public
and tier 3 walks that instead. The gap was found by asking whether the new
report type was covered, which is the answer to why that question is worth
asking every time.

One bug was found only by reading the output rather than the tests. Dedup ran
*after* the fit pass, which is dedup already paid for — and worse, it reported
the result as a judgement: a second run over the same week came back saying
last week's news was "not tied to anything about this founder", which is a
different claim and an untrue one. The filter now runs before the strong call.
Both the cost and the lie were invisible to a passing test suite and obvious in
one printed digest.

- **The tool layer is still one search seam.** Section 4.7 lists eight sources;
  the sweep asks the existing search one question per signal kind. Same
  narrowing as M2, same reason in section 8.
- **Cross-outlet dedup does not work.** `content_hash` catches the same page
  requoted and not the same event in two papers. That needs semantic
  comparison, which needs the embedder section 3 is waiting on.
- **"Then deepen" is blocked, as predicted.** The target is meant to be
  selected by eval, and tier 4 still reports no numbers because nobody has
  hand-labelled twenty outputs. Picking a specialist by intuition now would be
  the thing this milestone exists to avoid; the labels are the next piece of
  work, not more code.

  *Amended 2026-08-16.* Half right. The labels are still the work and still
  nobody's but the founder's — a label filed by the system it grades measures
  nothing, which is the entire reason the gate exists. But "not more code" was
  wrong: there was no command that collected an output, no command that asked
  a human what it was, and no file for the answer to live in. That is built
  (see section 6), so the block is now what it claimed to be. Two rubrics,
  twenty labels each, and the corpus fills itself from runs already being
  made.

### Reduced scope

If a working system is needed within a week: M0 only — the spine, Market
Research alone, eval tiers 1–3. That is a useful cited-research tool on its own,
and later specialists slot into proven infrastructure.

---

## 8. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| **Tool layer overrun** | High — most likely source of schedule slip | Scrapers break, APIs rate-limit, forum access terms shift. Budget accordingly; prefer official APIs; VCR fixtures so eval runs do not depend on live sources. |
| Sycophantic Critic | Fatal to product value | Separate context, different provider, required `what_would_change_my_mind`, adversarial eval on every prompt change |
| Fabricated research | Fatal to trust | Tier-3 groundedness in CI; derivation objects; sourced ranges over point estimates |
| Signal Scout noise | Feature muted, effort wasted | Hard weekly ceiling, mandatory fit justification, silence-is-valid eval, deferred to M4 |
| Memory rot | Slow quality decay, hard to diagnose | Explicit writes only, provenance on every row, `stale_after`, confidence caps on inferences |
| Judge miscalibration | False confidence in quality | Hand-label agreement gate before any judge score is trusted |
| Cost drift | System used rarely instead of daily | Cheap/strong split; per-run token budget; per-run token counts per tier in Langfuse. Dollar cost waits on real muse-spark prices — LiteLLM holds none for a custom base, and a zero rendering as a free run is worse than a blank field |

## 9. Open questions

1. **Founder onboarding depth.** How long is the initial profile interview
   before the system is useful? Too short and fit-scoring is weak; too long and
   nobody finishes it.

   *M1 answer, provisional:* five opening questions — one per fact kind — plus
   model-proposed follow-ups queued behind them, under a hard ceiling of twelve.
   One live interview at five questions produced ten usable facts, which was
   enough for a later research session to work from. The ceiling exists because
   a long interview is abandoned halfway, and half an interview is worse than a
   short one: the founder believes they have been understood. Abandoning is
   supported rather than punished — the transcript and facts are written turn by
   turn, so Ctrl-D at question three keeps questions one and two. `questions_asked`
   is reported so the right depth stays a measurement rather than a guess.
2. **Source access terms.** Reddit and several data sources have shifting API
   terms. Confirm what is permissible before M0's tool work.
3. **Evidence strength rubric.** `anecdote | signal | proof` needs written
   criteria so agents classify consistently, and `EvidenceScore` needs a defined
   aggregation over `direction` x `strength` — a weighted tally, not a single
   opaque number, so the founder can see what drives a verdict. Draft during M2.

   *M2 answer:* both live in `agents/evidence.py`. `STRENGTH_RUBRIC` is written
   into every schema that offers the three choices to a model, for the same
   reason the fact kinds needed a glossary. The aggregation weights 1/3/9 —
   wide gaps, because near-equal weights let volume masquerade as quality, and
   volume is the cheap thing to accumulate.

   The rubric forced one thing the original note did not anticipate: **weight
   alone cannot express "no pile of anecdotes adds up to a proof."** With any
   finite weight, enough anecdotes eventually outweigh a proof, and a founder
   with twenty enthusiastic conversations and zero sales would read as
   validated. So the score has two axes that must be consulted together —
   weight, and `has_proof`. The Critic's `proceed` verdict is checked against
   the second, and a `proceed` on nothing of proof strength is flagged rather
   than rewritten: silently overriding the model would make the Critic
   unfalsifiable in the other direction, which is the same disease.
4. **Cheap-tier model selection.** Which specific model per provider fills the
   cheap tier is a benchmark question, deferred to M3.

   *Superseded 2026-08-16:* the cheap tier now resolves to
   `muse-spark-1.2-contributor` like every other tier, so there is no cheap
   model to select. The question returns if a second model is ever sanctioned.
   The M3 answer is kept below as the record of what was running when the
   cheap-tier reading pass was built and measured.

   *M3 answer, forced rather than chosen:* `muse-spark-1.1`, because it is the
   third of the three models this API serves and the bands map onto them in
   order. There is no benchmark here and it would be dishonest to call it one —
   with three models and three tiers the assignment has no degrees of freedom.
   What M3 did build is the thing that makes the question answerable later: the
   cheap tier now has a job with a measurable output, and a run reports what
   share of page text its reading pass kept and how often that pass had to fall
   back. A model too cheap to quote a page verbatim shows up as a rising
   fall-back count rather than as a vague sense that results got worse. The
   benchmark becomes real when a second provider exists.

## 10. Decisions

| Decision | Chosen | Rejected |
|---|---|---|
| Audience | Product for founders; author is user #1 | Personal-only tool; portfolio project |
| Build order | Walking skeleton — all agents shallow, then deepen | One agent deep first |
| Topology | Supervisor + stateless specialists | Blackboard; sequential pipeline |
| Stack | Python + LangGraph + LiteLLM + Postgres/pgvector | Claude Agent SDK (provider lock-in); raw hand-rolled loop |
| Interface | CLI first, API-first orchestrator | Web app day one; chat-app frontend; notebook-only |
| Provider | Agnostic adapter; Meta Model API `muse-spark` family across the three tiers | Single-provider build; picking real models before the spine exists |
| Evals | Parallel with implementation, from first commit | After the system works |
| Signal Scout | Full spec, built at M4 | Pulled forward to M2; deferred indefinitely; made the centerpiece |

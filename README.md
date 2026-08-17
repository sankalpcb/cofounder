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
Build record: [`2026-08-15-founder-agent-status.md`](docs/superpowers/specs/2026-08-15-founder-agent-status.md).
All specs and how they relate: [`docs/superpowers/specs/`](docs/superpowers/specs/README.md).

## Status — M0 through M4

All seven specialists are built. What each milestone added, and what it
knowingly left out, is below.

**M0 and M1 — the spine and memory.** Market Research runs end to end, and so
does the founder interview that fills memory. All seven stores are implemented
behind one protocol, with ranking, slice assembly, and a CLI over the whole
thing.

Verified live, not just against fakes: an interview stores ten correctly typed
facts, and a *separate* research session — sharing nothing but the database —
reaches the model carrying those facts, files its findings as evidence against
a named idea, and refuses to invent a TAM the sources do not support.

All three tiers resolve to `muse-spark-1.2-contributor` on Meta's Model API.
The tiers remain as a routing vocabulary, but no ordinary call spends itself on
a lesser model. The Critic is the one exception: its contrarian lane resolves
to `muse-spark-1.2`, because a Critic sharing the orchestrator's model shares
its blind spots exactly.

Semantic recall is the one part of M1 not running: that provider serves no
embedding model, so retrieval is lexical, recency and confidence today, behind
an `Embedder` seam in `models/embeddings.py`. The `vector(1536)` columns stay
null rather than being filled by a model nobody chose — the dimension is
semi-permanent, and a wrong choice costs a re-embed of everything ever stored.

**M2 — six thin specialists.** All six interactive specialists, and `founder
run` takes an idea from research through to a critique that can come back
`kill`.

**M3 — evals deep and hardening.** The adversarial suite, a judge nobody is
allowed to believe yet, and the cheap/strong split. Research and Competitor
now read their pages on the cheap tier and interpret them on the strong one,
and every run says what that saved.

All six of those adversarial scenarios pass against live models. Getting there
took four runs and five fixes, and not one of the first three failures was the
failure mode under test — they were the system's own edges, which is the
argument for running the suite rather than reasoning about it.

**M4 — Signal Scout.** The seventh specialist, and the only one nobody asks
for. `founder scout` is meant for a cron. It sweeps for change events — one
query per signal kind — reads every page on the cheap tier, scores fit against
your profile on the strong one, and then surfaces almost none of it: at most
three a week, each pointing at the specific fact about you it intersects, with
anything touching an idea you already killed staying buried unless the change
undoes the reason you killed it.

Most weeks it will tell you nothing, which is the correct answer. It says what
it read and why each thing stayed buried, because a feature that prints nothing
is indistinguishable from one that is broken, and both get muted.

Confirmed live on its first run: a real model read a week of mundane news,
found the change events, and surfaced none of them.

Competitor was the one row that failed that run, at a measured one-in-six —
the model occasionally invents placeholder companies ("Transit", "Acme Corp")
instead of reading the page, and the quote check drops them, exactly as it
should. The bug that exposed was ours: an empty map was blamed on the search
and the founder was told to broaden it, when the search had already returned
the right page and the *reading* was what failed. Those are now two different
warnings with two different remedies.

What remains of M4 — take the lowest-scoring specialist by eval and go deep —
is blocked on tier 4, which still reports no numbers because nobody has
hand-labelled anything. Choosing a target by intuition is the thing that
milestone exists to avoid.

**Calibration.** That block used to be doubly stuck: there was no way to file a
hand label either. There is now. `ideate` and `critique` collect what they
produce into `calibration/<rubric>.json`, `founder label <rubric>` walks you
through them — no model, no key, every answer saved before the next question —
and `founder calibrate <rubric>` measures how often the judge agreed with you.
`founder calibration` says how many labels are left.

`calibration/` is gitignored, so a fresh clone starts with an empty corpus and
fills it by being used. That is deliberate rather than an oversight: what
`ideate` collects is a founder's unlaunched ideas, their budget and their
edge, which is not something a public repository should carry. Nothing needs
it to travel — the gate is one person's judgement, and both `label` and
`calibrate` read the corpus off disk.

A stored agreement carries a fingerprint of the judge it describes: the model,
the system prompt, and the wording of the scale. Change any of them and the
number retires itself, because 100% agreement is a fact about one judge and
sharpening a rubric's labels is the most likely thing anyone does next.

## Quickstart

```bash
docker compose up -d          # Postgres + pgvector on :5434, migrations auto-applied
uv sync
cp .env.example .env          # then fill in the keys
uv run founder migrate        # applies anything the container's volume missed

uv run founder onboard        # the interview: six questions, then follow-ups
                              # Ctrl+Z stops; running it again picks up where you left off
uv run founder profile        # what the system knows, and where it learned it
uv run founder reset          # forget this founder entirely, and start over
uv run founder reset --onboard  # ...and go straight back into the interview

uv run founder ideate         # ideas grounded in your edge, or questions if it can't
uv run founder idea add "Claim denial autopilot" --one-liner "Chase denied dental claims"
uv run founder run "Claim denial autopilot" --one-liner "Chase denied dental claims"
uv run founder idea kill "Claim denial autopilot" --reason "Overjet already ships it"

uv run founder scout          # for a cron: usually silent, and says why

uv run founder calibration    # how far tier 4 is from reporting a number
uv run founder label idea_non_genericity   # you grade what ideate collected
```

`founder run` is the whole loop: it researches the idea, files what survives
verification as evidence, and then hands that evidence to the Critic. The
specialists are also available one at a time.

| Command | Does | Failure mode it fights |
|---|---|---|
| `ideate` | Proposes ideas, each citing a profile fact and a page showing real pain | Generic slop |
| `research <topic>` | A cited dossier: size, incumbents, why now, risks | Hallucinated numbers |
| `compete <idea>` | Who exists, what they charge, who died trying | "No competitors found" |
| `validate <idea>` | Tests that can fail, with kill criteria written first | Tests designed to pass |
| `plan <idea>` | MVP scope with exclusions, pricing, dated actions | Advice-shaped output |
| `critique <idea>` | Argues the idea is bad, and may say `kill` | Sycophancy |
| `run <idea>` | Research, then critique of what the research found | — |
| `scout` | Sweeps for windows that opened; surfaces at most three a week | Noise |
| `label <rubric>` | You grade collected outputs, so tier 4 can be believed | Judge miscalibration |
| `calibrate <rubric>` | Measures the judge against your labels | Judge miscalibration |
| `calibration` | How many labels each rubric still needs | — |

Nothing here kills an idea on your behalf. A `kill` verdict is recorded as a
decision and printed with the command to act on it; retiring the idea stays
yours, because the kill reason outlives the run that produced it.

`migrate` is a command rather than a container detail because compose applies
migrations only to an empty volume — a database created before a migration was
written would never see it.

## Watching a run

Every run can write itself to a self-hosted Langfuse: one trace per command,
a span per orchestrator stage, and every model call underneath with the tier
and lane it resolved to and the tokens it spent. The retries are visible too —
a schema violation or a reply truncated mid-reasoning appears as its own
observation, which is what turns "how often do these models need the
correction round" into a number.

```bash
uv sync --extra observability
docker compose -f docker-compose.langfuse.yml up -d   # six containers; give it a minute
open http://localhost:3000                            # create a project, copy its keys
```

Then put `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` and run
anything. It is a separate compose file because `docker compose up -d` exists
to give the tests a database, and booting ClickHouse, Redis and MinIO for that
would be a tax on the common case.

**All of it is optional and none of it can break a run.** With the keys unset
the tracer is a no-op, which is how CI and tiers 1–3 run. With the keys set and
the stack down, the first failure prints one line and the run continues
untraced — losing a research run because a trace server was unreachable would
be an absurd trade.

Token counts are real; **cost is deliberately blank**. LiteLLM holds no price
for `muse-spark` reached through a custom base, and a zero rendered as a free
run is worse than an empty field. Real prices go in one mapping in
`models/registry.py` and the field fills in.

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

## How a fact earns its place

Memory is the differentiating asset, so its failure mode is the expensive one:
a profile of plausible generalities — "technical founder", "interested in AI" —
that fits anybody and grounds nothing. The mechanisms mirror the research
agent's, pointed at a different kind of source.

1. **Every fact quotes the founder.** The interview copies a span from the
   answer and checks it against what was actually said, the same string
   comparison that verifies a research citation. A fact the founder did not
   say is discarded and *reported as discarded*.
2. **Inference is labelled and capped.** A fact an agent concluded rather than
   was told is stored as `inferred:<agent>` at confidence 0.7 or less, so a
   guess can never outrank a statement in retrieval.
3. **Facts about money and time expire.** Capital and constraint facts get a
   horizon, defaulting to 90 days, because "I have six months of runway" is a
   different sentence in March and in September.
4. **Contradictions are surfaced, never resolved silently.** A newer fact
   supersedes an older one in retrieval; both rows survive, and the
   disagreement is shown to the founder — the only person who knows which is
   true.

The interview opens by asking where the founder already exists in writing, and
then goes and reads it. A LinkedIn About section is the founder's own account
of what they shipped and who they know, written with more care than anything
they will type from memory at question four — and asking them to paste it back
is asking for something the system can fetch itself. URLs are pulled out by a
regex and never sent to a model to find: a model that alters one character of a
URL produces a link that looks right and resolves to nothing.

Pages are fetched through Tavily's extract endpoint, which reaches LinkedIn —
an anonymous GET gets a 999 and nothing else. Each page is cached in `sources`
before it is mined, so the text a fact quotes is still on disk when something
later asks what the fact rests on, and every fact read off a page is stored
against that URL rather than as `stated_by_founder`: the founder wrote it, but
not here, and the difference is worth keeping.

Most of a fetched page is furniture. Navigation, sign-in links, avatars, and
the `N/A` LinkedIn returns for every section left blank are all quotable, which
would make the verbatim-quote rule worthless — a fact can cite a nav menu and
pass. So pages are scrubbed before the model sees them, and one that has
nothing left is treated as a link that failed rather than a page that was read.

What could not be read is the only thing the founder is asked to paste, and the
question names it — and, when there is one to give, says why: *"I could not
read https://linkedin.com/in/you (401 Client Error: Unauthorized)"*. A dead
page, an expired key and a timeout otherwise arrive as the same sentence, and
two of those three are fixable in a minute by someone who knows which one they
have. A founder whose links all came back never sees the question; a founder
with no `TAVILY_API_KEY` sees it for every link, told exactly that, which is
the interview this system had before it could read anything.

That fallback is also why the interview does not read answers through
`typer.prompt`. A terminal in canonical mode caps a line at `PC_MAX_CANON` —
1024 bytes on macOS — and silently stops accepting characters past it, so the
founder with the most to say was the one the prompt refused. `prompt.py` runs
the terminal in raw mode instead, where there is no such buffer.

While it waits, it says so. A model call takes seconds and reading a profile
takes longer, and a terminal that has stopped saying anything is
indistinguishable from a hung one — the reasonable response to which is to kill
it. `progress.py` wraps the tracer, so anything that opens a step or a
generation spins, which means every command inherits this rather than just the
interview. Two rules keep it from becoming noise: nothing is drawn for the
first third of a second, because `tracer.step` wraps millisecond-long local
work like `assemble slice` as well as network calls; and a `run` never spins,
because a run spans the whole command including every second the founder spends
typing. Redirected output is never animated.

The interview can be walked out of at any question. Ctrl+Z, Ctrl+C and Ctrl+D
all end it the same way, and none of them lose anything: facts are written per
question and turns per exchange, so what is stored is whatever was answered
before the key was pressed. Ctrl+Z deliberately does not suspend the process —
a stopped job dies with SIGHUP when its terminal closes, and closing the
terminal is the next thing a founder pressing that key tends to do.

`founder onboard` then picks up at the first question not yet answered. It
knows which those are from the transcript rather than from a progress column:
the interview writes its turn once an answer is in hand and abandoning happens
before that line, so a question in the transcript is a question that is done.
A question answered with a blank line counts as done too — the founder declined
it, and re-asking what they declined is a poor welcome back. Follow-up
questions are not resumable; they are generated from an answer at runtime, so a
founder who stops mid-thread resumes at the next unanswered opener.

Nothing here is a one-way door: `founder reset` deletes a founder and
everything that hangs off them, so an interview that went wrong can be started
over rather than lived with.

## Tests

```bash
uv run pytest                 # tiers 1-3: free, no LLM, no network
uv run pytest -m tier5        # every failure mode, against real models
uv run pytest -m live         # hits real APIs, costs quota
```

| Tier | Checks | Cadence |
|---|---|---|
| 1 Contract | Schema validity, required fields | every commit |
| 2 Tool | Parsers and transports against fakes | every commit |
| 3 Groundedness | Every citation's quote appears in its cached source | every commit |
| 4 Rubric | Subjective quality via a judge, if it has earned it | nightly |
| 5 Adversarial | One scenario per named failure mode | pre-release |

The `db` marker covers the store contract, which runs against both the
in-memory and Postgres implementations so the test fake cannot drift from the
real thing. It skips when no database is reachable.

### How a check earns its place

The adversarial suite exists because each specialist has one thing it gets
wrong, and the design fights that thing specifically. Every scenario therefore
runs twice: once against a model *trying* to commit the failure, and once
against one that is not. A check written next to a working agent asserts what
the agent already does, and would pass forever without ever having been able to
fail.

That pairing runs for free on every commit, which also splits the seven rows
into two kinds worth telling apart:

- **Structural** — the agent refuses before the model is consulted, so a model
  doing its worst still cannot produce the failure. Ideation is here: with no
  skill, network or obsession on file it asks questions instead of proposing,
  and never calls the model at all.
- **Checked** — nothing in the code prevents it, and the check is what notices.
  The other six are here, the Critic included: all three of its structural
  defences are built, and none of them stops a model from typing `proceed`.
  Signal Scout is the sharpest version of this. Three of its four defences
  against noise are structural, and the failure mode runs through none of
  them — noise arrives as a high fit score, which is the model's own number.

A row moves from checked to structural when someone closes its failure mode.

Tier 4 reports no numbers. The judge is built, it grades on a model the agent
under judgement was not using, and it is not believed: a rubric produces a
score only once hand labels say it agrees with a human above 80% across at
least twenty outputs, and nobody has labelled anything yet. The number is
withheld rather than caveated, because a number with a warning attached is
still the part that gets quoted.

The labels have to be yours. A label filed by the system it grades measures
nothing, which is the whole reason the gate exists — so `founder label` is the
one command here that is a person reading output and nothing else.

## Layout

| Package | Owns |
|---|---|
| `orchestrator/` | Planning, routing, synthesis, CLI |
| `agents/` | Specialists: prompt, tool allowlist, output schema |
| `tools/` | Search, fetch, scrape. Pure functions, no LLM |
| `memory/` | Seven stores, slice assembly, retrieval |
| `models/` | Provider adapter, tier routing, capability declarations |
| `telemetry/` | The tracer port, a no-op, and one Langfuse adapter |
| `evals/` | Adversarial scenarios, rubrics, and the judge's leash |

Provider agnosticism is a hard requirement: every model call goes through
`models/`, and no provider SDK is imported outside it. Agents ask for a
capability tier — strong, mid, cheap — never a vendor.

Observability follows the same rule for the same reason: every observation
goes through `telemetry/`, and `import langfuse` appears in exactly one file.

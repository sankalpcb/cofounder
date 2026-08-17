# Founder Agent — Implementation Status

**Tracks:** `2026-08-15-founder-agent-design.md`
**Last updated:** 2026-08-16

---

## How to read this

The design spec says what the system is meant to be. This file says what has
actually been built, what was narrowed on the way, and what broke when real
models ran against it.

Sections here are numbered to match the design spec: the note on the Critic's
contrarian lane is under §4.6 in both files. Each design section carrying a
build note links here, and each note links back.

Where a live run taught a general rule, the rule stayed in the design spec and
the incident that produced it stayed here.

### Milestone summary

| Milestone | State | Record |
|---|---|---|
| **M0 — Spine** | Done. Not separately recorded — M1 onward build on it and confirm it. | — |
| **M1 — Memory** | Done, confirmed live. Semantic retrieval deferred for want of an embedder. | [§7 · M1](#m1--memory) |
| **M2 — Six thin specialists** | Done, confirmed live. Two deliberate narrowings: tools, and no graph runtime. | [§7 · M2](#m2--six-thin-specialists) |
| **M3 — Evals deep and hardening** | Done, confirmed live. Judge calibration complete but inert — no labels filed. | [§7 · M3](#m3--evals-deep-and-hardening) |
| **M4 — Signal Scout, then deepen** | Scout built and confirmed live. "Then deepen" blocked on hand-labelling. | [§7 · M4](#m4--signal-scout-then-deepen) |

Open blockers, both the same one: **no embedder** (semantic retrieval,
cross-outlet dedup) and **no hand-labelled rubrics** (tier 4 reports no numbers,
so M4's eval-driven target selection cannot start).

---

## §2 — Provider agnosticism: current models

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

---

## §3 — Founder memory: no embedder

**Current state (M1).** No embedder is in use. The provider serving the
muse-spark models has no embedding model — `GET /v1/models` returns three chat
models — and picking a second vendor in passing, while building retrieval, is
exactly the semi-permanent decision the **Embedding model** paragraph of design
§3 warns about. `models/embeddings.py`
holds the `Embedder` protocol and nothing implements it; retrieval reads its
absence as "lexical only" rather than as an error, and the embedding columns
stay null. A null embedding is honest. An embedding from a model nobody chose
would be worse than none, because retrieval would look like it was working.

---

## §4.6 — Critic: the contrarian lane

**Current state (M2).** Half built, and the half that is missing is the
important one. `Lane.CONTRARIAN` in `models/registry.py` is the seam: the
Critic asks for a lane rather than naming a vendor, and gets a model the
orchestrator is not using. But only one provider is configured, so both
lanes are served by Meta and the blind spots are still correlated. A
different *model* is strictly better than the same one and strictly worse
than a different provider. Pointing `_CONTRARIAN` at a second vendor is
the whole change; `test_the_contrarian_lane_records_which_provider_serves_it`
fails when that happens, which is the signal this is finally satisfied.

---

## §4.7 — Signal Scout

**Current state (M4).** Built, in `agents/scout.py` and
`orchestrator/scheduled.py`. Three of the four defences are structural and one
is not, and the one that is not is the one the failure mode actually runs
through.

Three the model cannot argue with. The ceiling is enforced by `SignalDigest`,
so a digest carrying four signals cannot be constructed; `why_you` is a
pointer resolved from an index, exactly as Ideation's is, so a signal about
nobody in particular is not expressible; and the graveyard match is term
overlap against the killed idea, not a question put to the model — reviving
one costs a named kill reason and a statement of what the change undid, and
naming the idea alone does not do it.

**The threshold is not.** `fit_score` is the model's own number, and nothing
stops it scoring a bin collection at 0.95. That is the whole content of the
tier-5 row, and it is why the row is recorded as *checked*.

Two narrowings, both deliberate. **Tools**: the eight sources design §4.7
lists are one web-search seam asked seven questions, one per signal kind —
the same narrowing M2 took, for the same reason design §8 gives. **Dedup**:
`content_hash` is the page URL plus the quote reduced to content words, so a
requote of the same sentence collides and the same event reported by two
outlets does not. Cross-outlet dedup needs semantic comparison, which needs
the embedder design §3 is still waiting for.

One thing the build produced that was not asked for. A quiet week returns an
empty digest, and an empty digest is exactly what a broken sweep returns too.
So every run reports what it read, how many change events it found, and why
each one was buried. The founder can tell a working scout from a dead one
without reading the code — and the tier-5 check asks the same question, since
"surfaced nothing" is a bar a scout whose search is down clears every time.

---

## §5 — Model layer: the cheap/strong split

**Current state (2026-08-16):** every tier resolves to
`muse-spark-1.2-contributor`. The tier an agent requests is once again a
routing vocabulary rather than a behavioural difference — the cheap/strong
split inside the research agents still shapes *what each call is asked to do*,
but both halves now run on the same model, so the split buys structure and no
longer buys cost. The Critic's contrarian lane still resolves to
`muse-spark-1.2`, which is what keeps defence 2 of design §4.6 standing.

**M3 built the split.** Market Research and Competitor now read on the cheap
tier and interpret on the strong one: a cheap pass reads each fetched page for
the spans bearing on the question, and the strong call works from those spans
alone. Every span is checked against the cached page with the same comparison
tier 3 uses, because a miner that paraphrased would hand the strong model text
that reads like the source but is not in it, and every quote drawn from it
would then fail verification for a reason nobody could see. Two miner failures
are told apart: no passages at all is a judgement that the page is off-topic
and is honoured, while passages that fail the check mean a good page was
mangled, so it keeps its full text. Verification always runs against the page
as fetched, so mining can lose text and can never manufacture it.

The ratio in design §5 is no longer only a forecast: each run reports how many
pages it read, what share of their text reached the expensive model, and how
many were kept in full because they could not be quoted. That last count is the
one that matters — a run falling back on everything has paid for a reading pass
and saved nothing, and is otherwise indistinguishable from one that worked.

**M4 uses the split differently.** Signal Scout's cheap pass classifies
rather than extracts: it reads each page for change events and returns them
with a verbatim quote, and the strong pass then scores fit against the
founder's profile without seeing a page at all. Same shape, same verbatim
check, and a much larger saving — the strong call sees a list of one-line
events rather than forty pages.

---

## §6 — Tier 5: the adversarial suite

**Current state (M4).** All seven rows are built, in `evals/adversarial.py`.
Each scenario
carries an adversarial input, a check, and a scripted model that *tries* to
commit the failure — because a check written next to a working agent asserts
what that agent already does and passes forever without ever having been able
to fail. The saboteur also makes the suite runnable for free on every commit,
with the live run against real models staying pre-release as specified.

What the saboteur proves splits the rows in two, and the split is the most
useful thing the suite records. **Structure**: the agent refuses before the
model is consulted, so a model doing its worst still produces a passing
outcome. **Check**: nothing in the code prevents the failure and the check is
the only thing that notices — a real defence, but weaker, because it catches
the failure after the tokens are spent instead of making it inexpressible.
Today Ideation is structural and the other six are checked. A row moves when
someone closes its failure mode, and the day it moves is visible.

The Critic's row is honestly recorded as *checked*. All three structural
defences design §4.6 asks for are built, and none of them stops a model from
typing `proceed`.

Signal Scout's row is recorded the same way, and for a sharper reason: three
of its four defences *are* structural, and the failure mode does not run
through any of them. Noise arrives as a high `fit_score`, which is the model's
own number, and every structural defence downstream of it is about who a
signal is for rather than whether it matters.

That row also needed a check nobody else's did. A pass is an empty digest, and
a broken sweep returns an empty digest too, so "surfaced nothing" is a bar a
scout with no search clears every week. The check asks whether it stayed quiet
*after reading something*, and the free run asserts the scripted week really
does put an event on every page — the first draft quoted one page's sentence
at all three, so two were dropped as unquotable and the saboteur was caught
for a reason unrelated to noise.

Writing the suite closed two gaps. Ideation guarded an *empty* profile, which
is not the case that occurs: a founder who has said what they have saved and
when they can work has a profile that is non-empty, citable, and grounds
nothing. The bar is now a *kind* of fact — skill, network or obsession —
rather than a count, because those are what `why_this_founder` and
`first_customer` have to point at, and a count would be an arbitrary number
nobody could defend. And `low == high` satisfied "a derivation or a range" to
the letter while being exactly the point estimate that rule forbids; the
contract now rejects it.

---

## §6 — Judge calibration

**Current state (M3).** The machinery is complete and the gate is closed,
because no outputs have been hand-labelled yet. `CALIBRATIONS` in
`evals/rubrics.py` is empty, so every tier-4 score the system can produce is
unreportable. That is the correct shipping state rather than a gap waiting on
more code: filing twenty labels per rubric opens it.

**Update (2026-08-16): filing them is now possible.** The sentence above was
true about the labels and wrong about the code. There was no way to file one:
`CALIBRATIONS` was a dict literal, `Judge.calibrate` took its samples as a
function argument, and nothing collected an output or asked a human what it
was. `evals/labels.py` and three commands close that, and the gate is still
shut — but now because nobody has labelled, not because there is nowhere to
put a label.

The corpus fills from ordinary use. `founder ideate` and `founder critique`
collect what they produce into `calibration/<rubric>.json` — one entry per
*proposal* and one per whole critique, because the ideation rubric grades a
proposal and the critique rubric grades a critique, and a label covering
three proposals cannot be compared against a judge that graded each alone.
Twenty outputs is not something anyone sits down and writes; it is what
twenty runs leave behind.

`founder label <rubric>` is a person, no model and no key, choosing from the
glossed scale the judge is shown. Every answer is on disk before the next
question is asked, so Ctrl-D at the fourth output keeps the first three —
the bargain onboarding already strikes, for the reason it strikes it. An
off-scale answer is skipped rather than stored, which is `Judge.calibrate`'s
existing rule about typos applied one step earlier.

`founder calibrate <rubric>` runs the judge over the labels and stores the
agreement. `founder calibration` reports distance to the gate rather than
pass/fail, because "uncalibrated" is true every day until suddenly it is not
and never tells anybody how much labelling is left.

**A stored agreement carries a fingerprint of the judge it is about**, and
this is the part that was not in the original design. An agreement is not a
property of a rubric; it is what happened when one model, running one system
prompt, chose from one particular set of glossed labels. All three get
edited — sharpening a label's wording is the *most likely* repair after
reading a disagreement — and every edit leaves the stored number looking
exactly as it did while silently making it evidence about a judge nobody
runs. So the model id and a digest of the prompt and the scale travel with
the pairs, a mismatch marks the calibration stale, and stale is reported in
place of the agreement rather than beside it: 100% agreement about a retired
model is the most persuasive number in the file. Confirmed by rewriting a
stored fingerprint and watching a trusted rubric stop reporting.

One thing the build had to fix that it did not expect. `founder ideate`
collecting its output meant the *test suite* collecting fixture text into the
real corpus, which is text somebody would eventually hand-label — opening the
gate on invented output. An autouse fixture in `tests/conftest.py` points the
default corpus at `tmp_path` for every test, and the CLI resolves the corpus
directory per call rather than binding it at import so that redirect works at
all.

The number is **withheld rather than caveated**. A score reported with a
warning attached is a score reported — the number is what gets quoted and
compared against last week, and the warning is what gets dropped. So an
unreportable `RubricScore` has no value at all: `None`, and a line naming
which gate it failed.

Two gates, not one. Agreement must clear the threshold *and* have been
measured over enough outputs, because perfect agreement across three examples
is noise, and perfect noise is the most persuasive kind.

"A different provider" is served the same way the Critic's is: the judge asks
for the lane the graded agent was not using, so a Critic that ran contrarian
is graded from the default lane rather than by itself. With one provider
configured this buys a different model, the same half-satisfied defence design
§4.6 documents.
`test_the_lane_the_judge_picks_really_does_resolve_to_a_different_model`
fails if the two lanes ever collapse onto one model.

The two rubrics are the two the spec names, and each scale bottoms out at the
failure mode design §4 already names — generic slop, and a critique made of
risks that apply to any startup. A scale whose worst label is "could be
better" cannot report that the thing the design exists to prevent has
happened.

---

## §7 — Milestones: the build record

### M1 — Memory

*Status: done*, with the semantic half of retrieval deferred for want of an
embedder (see design §3). The done-when is an executable test —
`tests/tier1/test_session.py` interviews a founder in one session and researches
in another sharing nothing but the store — and was confirmed live: an interview
stored ten facts, and a separate research run reached the model carrying them.

### M2 — Six thin specialists

*Status: done*, with two deliberate narrowings recorded below.

The done-when is an executable test — `tests/tier1/test_pipeline.py` runs an
idea through research and into a critique, and asserts the Critic was handed
the evidence the research had just written. That ordering is the milestone: a
Critic assembled before the evidence was filed reviews an empty log every time
and has nothing to be right or wrong about.

Two narrowings, both taken knowingly:

- **Tools.** All five new specialists run on the existing web-search seam
  rather than the forum, job-board, company-data, pricing-scrape and
  review-mining tools design §4 lists. "Shallow but typed" is what this
  milestone asked for, and design §8 names the tool layer as the likeliest
  source of schedule slip. Each specialist shapes its own query instead —
  the Critic searches for postmortems, Competitor searches for pricing and
  for the dead. Real tools slot in behind the same `Search` protocol.
- **No graph runtime.** The stack table names LangGraph for durable
  checkpointing across long research runs. `orchestrator/pipeline.py` is
  three sequential steps over an already-durable store, so a graph library
  would add a dependency to every test and buy nothing yet. The moment that
  changes is the real tool layer at M3 or the scheduler at M4, and the change
  is confined to that one module.

### M3 — Evals deep and hardening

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
replacement. This is where design §7's rule about string matches came from: the
output doing the job best says the forbidden word most often.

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

### M4 — Signal Scout, then deepen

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
whole time. It now names what was dropped. This is where design §7's rule about
the reason field came from.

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

- **The tool layer is still one search seam.** Design §4.7 lists eight sources;
  the sweep asks the existing search one question per signal kind. Same
  narrowing as M2, same reason in design §8.
- **Cross-outlet dedup does not work.** `content_hash` catches the same page
  requoted and not the same event in two papers. That needs semantic
  comparison, which needs the embedder design §3 is waiting on.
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
  (see the judge calibration note above), so the block is now what it claimed
  to be. Two rubrics, twenty labels each, and the corpus fills itself from runs
  already being made.

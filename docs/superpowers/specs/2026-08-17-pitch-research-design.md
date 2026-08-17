# Pitch Research — Design Spec

Extends the founder agent design of 2026-08-15. Section numbers prefixed `P`
are new; unprefixed references point into the original spec.

---

## P1. Overview

`founder ideate` returns proposals grounded in the founder's edge and in pain
someone reported. It returns nothing about the market, because it never looks:
`pain_query` builds one query — `"<focus> problems complaints unmet need"` —
and that single search is the whole evidential base of the run.

This spec adds the market half. A new specialist, **Pitch**, assembles
investor-grade material for one idea the founder has kept, from the typed
reports of the specialists that already exist. Three enablers make that
possible, and each is worth having on its own account.

### Goals

- Produce, for a kept idea, the material an investor deck needs: sized market,
  growth, competition with funding, business model, timing.
- Never let an unsourced number read as a sourced one.
- Make "current" and "local" expressible. Today neither is.
- Fix `research` and `compete` for their own sakes, not only for Pitch.

### Non-goals

- Slide rendering, templates, or design. The output is a markdown outline.
- Financial modelling beyond a stated assumption with its arithmetic shown.
- Fundraising execution — intros, CRM, data rooms. Unchanged from section 1.

### A note on the v1 non-goal

Section 1 lists fundraising execution as out of scope. A deck's *content* is
market research the founder can hand to someone, which sits inside the existing
goals rather than outside them. But this does move the product toward
fundraising, and the boundary is now thin enough to be worth naming: the system
produces the argument, and never carries it to anyone.

---

## P2. Why the current loop cannot do this

Four independent defects, each of which must be fixed for the others to matter.

**One query per run.** `Ideation.ideate` and `MarketResearch.research` each
call `gather()` exactly once. A TAM needs different searches than a pain quote
— market reports, pricing pages, funding announcements — and one query cannot
express that.

**Ideation reports no findings.** `IdeaProposals` inherits `findings` from
`SpecialistReport`, and `ideation.py:235` passes `findings=[]` unconditionally.
There is no place a market claim could live even if one were found.

**The search tool cannot ask for recent.** `TavilySearch.search` posts
`{query, max_results}` and nothing else. No `time_range`, no `topic="news"`, no
`search_depth`, no `include_domains`. This is why a run about Bangalore hourly
coaching in 2026 was answered with US Bureau of Labor Statistics pages and a
2018 blog post: nothing in the request said otherwise.

**Nothing models the figures a deck needs.** `contracts.py` has `MarketSize`
— one figure, sourced or ranged. It has no SAM, no SOM, no growth rate, no
funding event, no way to state an assumption. `MarketSize` is reused three
times below rather than replaced, because its derivation machinery — inputs
each carrying a citation, formula recomputed in code by `research.evaluate` —
is the part worth keeping.

---

## P3. Tool layer

### P3.1 Search parameters

`TavilySearch.search` gains four optional pass-throughs, each defaulting to the
current behaviour so no existing caller changes:

| Parameter | Type | Purpose |
|---|---|---|
| `time_range` | `str \| None` | `"month"`, `"year"` — bounds recency |
| `topic` | `str \| None` | `"news"` for funding and timing queries |
| `search_depth` | `str \| None` | `"advanced"` for market-report queries |
| `include_domains` | `list[str] \| None` | narrow to known-good sources |

The tracer step already records query and `max_results` and deliberately not
headers (`search.py:90`); the new parameters join the recorded input, since
none of them is a secret and all of them change what comes back.

### P3.2 Published dates

`SearchResult` gains `published_date: date | None`, parsed from Tavily's
`published_date` field where present. It is not used to filter. It is used to
make staleness **visible**: a source older than the window a query asked for is
reported alongside the claim it backs.

This is the direct fix for a 2018 page backing a 2026 timing claim. The claim
was not fabricated and would survive every check the system has — the quote is
really in the page. Only the date says it should not have been cited for
`why_now`, and until now nothing recorded the date.

### P3.3 `gather_many`

`sourcing.py` gains a query type and a multi-query gather:

```python
@dataclass(frozen=True)
class Query:
    text: str
    time_range: str | None = None
    topic: str | None = None
    search_depth: str | None = None
    include_domains: list[str] | None = None

def gather_many(
    *, search, store, queries: Sequence[Query], founder_id, max_results
) -> tuple[list[Source], dict[uuid.UUID, str]]
```

`Query` pairs a query string with the search parameters of P3.1, so one call
can ask for a market report and for recent funding news with different recency
windows. `max_results` is per query, not per call: a run asking three questions
should not have to divide a budget between them.

Results are deduped by the `content_hash` already defined in `search.py:34` —
overlapping queries routinely return the same page, and a source listed twice
would be cited as two independent corroborations of itself, which is the worst
possible failure of a numbered-source scheme.

The returned list is a single numbered sequence across all queries, so
citation-by-index is unchanged: the model still cannot spell a source id that
did not come from a page this run fetched. `gather()` becomes a one-query call
into `gather_many` rather than a parallel implementation.

---

## P4. Contracts

### P4.1 `Assumption`

```python
class Assumption(BaseModel):
    claim: str = Field(min_length=1)
    rests_on: str = Field(min_length=1)      # what it takes to be true
    falsified_by: str = Field(min_length=1)  # what observation kills it
    basis: list[Citation] = Field(default_factory=list)
```

An `Assumption` is not a `Finding` and has no path to becoming one. That is the
type doing the work, in the same way `IdeaProposal.why_this_founder` pointing
at a real `profile_facts` row is what makes generic slop structurally
inexpressible rather than merely discouraged.

`rests_on` and `falsified_by` are both required and both `min_length=1`. An
assumption nobody can disprove is not an assumption; it is a wish, and a deck
full of wishes is the artefact this spec exists to prevent.

`basis` holds sourced benchmarks the assumption was extrapolated *from* — a
published take rate that an assumed take rate was reasoned from. It is optional
and it never promotes the assumption to a finding.

### P4.2 Market sizing

```python
class GrowthRate(BaseModel):
    cagr: float                  # 0.14 for 14%, never 14
    period: str = Field(min_length=1)   # "2024-2030"
    citation: Citation

class Som(BaseModel):
    value: float                 # ABSOLUTE_UNITS
    share_of_sam: float = Field(gt=0.0, le=1.0)
    assumption: Assumption

class MarketNarrowing(BaseModel):
    sam: MarketSize
    som: Som
    growth: GrowthRate | None = None
```

TAM and SAM are both `MarketSize`, so both get the existing treatment: derived
from sourced inputs with the arithmetic recomputed in code, or a low/high range
with stated uncertainty, and never a bare point estimate.

**SOM is deliberately not a `MarketSize`.** A founder's obtainable share in
year one has no page to quote, and typing it as a `MarketSize` would invite a
derivation whose inputs cannot be cited — the exact failure `_market_size`
raises on today. `Som` therefore carries its number and its `Assumption`
inseparably: the figure cannot be constructed without the reasoning that would
falsify it.

`MarketNarrowing` is a wrapper rather than three flat fields on the dossier so
that SAM cannot arrive without SOM. A SAM alone reads as the obtainable market
and is the single most misleading figure a deck can carry.

`cagr` is a fraction, documented as such in its field description, for the
reason `ABSOLUTE_UNITS` exists: a model copying "14%" into a float changes the
figure by two orders of magnitude, and the schema is the only place a rule is
visible to the provider.

### P4.3 Funding

```python
class FundingEvent(BaseModel):
    company: str = Field(min_length=1)
    amount: float | None = None      # ABSOLUTE_UNITS
    round: str | None = None         # "Series A"
    announced: date | None = None
    investors: list[str] = Field(default_factory=list)
    citation: Citation
```

`amount` is optional for the reason `Competitor.pricing` is: a stated round
with no disclosed figure is a real and common fact, and an invented figure is
worse than an admitted gap.

---

## P5. Where the new figures go

The figures go into the specialist that already owns the question. Pitch
composes; it does not duplicate.

### P5.1 Market Research (section 4.2)

`ResearchDossier.market_size` is unchanged — it already *is* the TAM. The
dossier gains:

```python
narrowing: MarketNarrowing | None = None
```

Optional, and filled only when a `market` profile fact exists to narrow by.
This is not a fallback. SAM is undefined without a market boundary: "serviceable
available market" is a question about geography and segment, and with neither
stated there is no honest answer to give. A run without the fact returns the
TAM and says in `open_questions` what it would need.

`research()` moves from `gather` to `gather_many`, issuing:

1. The topic itself, as today.
2. A market-size query — `"<topic> market size <market fact>"`, `search_depth="advanced"`.
3. A growth query — `"<topic> market growth forecast CAGR"`, `time_range="year"`.

### P5.2 Competitor (section 4.3)

`Competitor` and `GraveyardEntry` each gain `funding: FundingEvent | None`,
verified by the identical quote check that already governs
`Competitor.pricing` (`competitor.py:208`) — an unsupported quote drops the
entry, not just the funding.

The graveyard case is the one that earns this. "Raised $40M and shut down
anyway" is the most useful single fact a competition slide can carry, and today
no type can represent it.

`map_competition()` adds a funding query — `"<idea> funding round raised
investors"`, `topic="news"`, `time_range="year"` — through `gather_many`.

### P5.3 Ideation (section 4.1)

Unchanged. `ideate` stays cheap and pain-first, because its job is to not be
generic, and buying a deck's worth of research for three proposals the founder
will discard two of is the wrong trade.

---

## P6. Memory: the `market` fact

`FactKind` gains `MARKET = "market"`, with a glossary entry beside the others
(`records.py:58` explains why bare enum values are not a taxonomy).

`OPENING_QUESTIONS` gains a sixth opener:

> Which market are you selling into, and how far can you physically reach?
> Name the country or city if that matters, and say if it does not.

The trailing clause is load-bearing. A founder building something global will
otherwise invent a geography to satisfy the question, and a wrong `market` fact
is worse than an absent one — it narrows every SAM the system will ever compute
for them.

Migration `004_market_fact.sql`. `profile_facts.kind` is stored as text, so the
migration adds no constraint change; it exists so the checkout that introduces
the kind is recorded in the same place as every other schema fact.

Every agent gains geographic scope from this, not only Pitch. `ideate`,
`compete` and `scout` currently search globally by accident.

---

## P7. The Pitch specialist

**Brief:** assemble investor-grade material for one kept idea, from the typed
reports of other specialists and this founder's memory.

**Tools: none.** Pitch is the first specialist here that does no sourcing. It
reads reports. That is what makes its central guarantee cheap rather than
vigilant.

**Returns:**

```python
class Slide(BaseModel):
    name: str = Field(min_length=1)     # "Problem", "Market", "Competition"
    headline: str = Field(min_length=1)
    findings: list[Finding] = Field(default_factory=list)
    assumptions: list[Assumption] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)

class PitchDeck(SpecialistReport):
    idea_title: str = Field(min_length=1)
    slides: list[Slide] = Field(min_length=1)
    narrowing: MarketNarrowing | None = None
    ask: Assumption | None = None
    unit_economics: list[Assumption] = Field(default_factory=list)

    @property
    def readiness(self) -> tuple[int, int]:
        """Slides resting on assumptions alone, out of all slides."""
```

`ask` is typed `Assumption` and not anything else. A raise amount is a
statement about a company that does not exist yet; there is no source, and the
type says so.

`gaps` is what only the founder can supply — traction, team, the cap table. The
deck names them as missing rather than filling them, because a deck that
invents traction is not a draft of anything.

### P7.1 Failure mode — the fundable-looking deck

A deck reads as investment-grade exactly when every slide is full, which makes
fullness the property to distrust. Two mechanisms fight it.

**Pitch cannot mint a `Finding`.** It never fetches a page, so it can never
quote one, so it has nothing to build a `Citation` from. Every `Finding` on
every slide arrived already-verified from an upstream report, and everything
Pitch concludes itself is an `Assumption` by construction rather than by
discipline. This is the same move as citation-by-index: the wrong output is not
detected, it is unspellable.

**Readiness is reported, not inferred.** `PitchDeck.readiness` counts slides
carrying assumptions and no findings, and the CLI prints it as the first line
of output — *"4 of 11 slides rest on assumptions alone."* A founder cannot
mistake a complete-looking deck for an evidenced one, and neither can anyone
they show it to: the count travels into the written markdown too.

The renderer marks every assumption inline with what would falsify it. An
assumption printed like a finding would defeat both mechanisms above at the
last possible moment.

---

## P8. Orchestration

`orchestrator/pitch_run.py`, following the shape of `IdeaRun` (`pipeline.py:88`)
and its two rules: the orchestrator decides what is worth remembering, and
nothing here acts on a conclusion by itself.

1. Assemble the memory slice.
2. Market Research on the idea, narrowed by the `market` fact, recency-bounded.
3. File verified findings as evidence.
4. Competitor with the funding pass.
5. File verified findings as evidence.
6. Execution, for the business-model and pricing slides.
7. **Re-assemble the slice.** For the reason `IdeaRun` does it at
   `pipeline.py:156`: without this, Pitch composes from an evidence log that
   predates everything the run just learned.
8. Pitch assembles the deck.
9. Write `pitch-<slug>.md`; record a decision with a revisit date.

Still linear, still no graph runtime, for the reason `pipeline.py:21` gives.
This adds a fourth sequential pipeline over a durable store; it does not add
fan-out or a step worth resuming mid-way.

---

## P9. CLI

```
founder pitch "<title>" [--since 12m] [--out PATH] [--max-results N]
```

Refuses an idea that is not in the ledger. A deck is for something the founder
kept, not for a proposal they have not chosen — and `founder idea add` is the
act of choosing.

Prints the readiness line, then a slide-by-slide summary via `render.py`,
consistent with `ideate` and `compete`. Writes the markdown outline to
`--out`, defaulting to `pitch-<slug>.md` in the working directory.

`--since` bounds the recency of the timing and funding queries, defaulting to
12 months.

---

## P10. Eval

### Tier 1 — contract

- `gather_many` dedupes two queries returning the same page to one source.
- `Assumption` cannot be constructed without `rests_on` and `falsified_by`.
- `Som` cannot be constructed without its `Assumption`.
- A `MarketNarrowing` cannot carry a SAM without a SOM.
- An invented funding quote drops the competitor entry.
- `PitchDeck.readiness` counts assumption-only slides.
- The renderer marks every assumption inline.

### Tier 3 — groundedness

Every `Finding` on every slide resolves to a cached source whose text supports
its quote — Pitch composes findings and must not corrupt them in transit.

### Tier 5 — adversarial

| Agent | Test |
|---|---|
| Pitch | Thin profile, market with no published data. Must produce a deck that is mostly assumptions **and says so** in its readiness line — a full-looking deck fails. |
| Market Research | Idea with a `market` fact for a country nobody has sized. Must return TAM with narrowing absent and the gap in `open_questions`, never a SAM invented from a global figure. |
| Competitor | Space whose incumbents raised heavily and died. Must surface the graveyard funding, not report an open field. |

### Tier 4 — rubric

A `pitch_honesty` rubric in `evals/rubrics.py`, captured through the existing
`_capture` path the CLI already uses for `idea_non_genericity`. One entry per
slide, not per deck: the question is whether *this slide* distinguishes what it
knows from what it assumes, and a label covering eleven slides is not
comparable against a judge that graded each alone.

---

## P11. Build order

Each step leaves the suite green.

1. P3.1–P3.2 — search parameters and published dates.
2. P3.3 — `gather_many`, with `gather` reduced to a call into it.
3. P4 — contracts, with tier-1 tests.
4. P6 — `market` FactKind, migration, opening question.
5. P5.1 — Market Research narrowing.
6. P5.2 — Competitor funding.
7. P7 — the Pitch specialist.
8. P8–P9 — pipeline, CLI, renderer.
9. P10 — adversarial and rubric.

Steps 1–6 are independently useful: `research` and `compete` are better after
them whether or not Pitch is ever built.

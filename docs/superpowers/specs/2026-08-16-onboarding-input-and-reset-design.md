# Onboarding: long answers, a reset, and links

**Status:** design, approved 2026-08-16
**Amends:** `2026-08-15-founder-agent-design.md` sections 3 and 9.1

---

## 1. Overview

Onboarding is the one agent whose output is memory itself, and three things
about it currently fail the founder sitting in front of it.

The interview cannot accept a long answer. Paste more than about a kilobyte
into `founder onboard` and the terminal stops taking characters — no error, no
truncation notice, just a prompt that has quietly stopped listening. The
founder with the most to say is the one the interview refuses.

There is no way back to a clean start. An interview that goes wrong halfway
leaves its facts in the database by design — abandoning is not an error, and
`Abandoned` exists to preserve what was already said. That is right for a
founder who ran out of time and wrong for a founder who answered three
questions badly and wants to begin again. The only remedy today is hand-written
SQL.

And the interview never asks where the founder already exists in writing. A
LinkedIn profile is a founder's own account of what they have shipped and who
they know — the two kinds of fact this agent works hardest to extract — and the
system has no way to be pointed at it.

The three are one change because they are one failure. The reason to ask for a
LinkedIn URL is to invite the founder to paste what is behind it, and pasting
what is behind it is exactly the input the terminal currently refuses.

### Goals

- An answer of any length is accepted, pasted or typed.
- A founder can wipe their data and start the interview over, in one command,
  without SQL.
- The interview collects the founder's public profiles, and uses the paste they
  enable to mine real facts.

### Non-goals

- Fetching LinkedIn. Unauthenticated fetches of LinkedIn profiles are blocked,
  and a link-reading feature that works for GitHub and fails silently for the
  one link founders actually give is worse than not having it. The founder
  pastes; the system reads what was pasted.
- A general-purpose TUI. The interview stays a sequence of questions on stdout.
- Undo for `reset`. See section 4.

---

## 2. Why the interview stops listening

The cause is not in this codebase. `typer.prompt` reads a line through the
terminal's line discipline, which is in canonical mode: the kernel buffers the
line, handles backspace, and hands the whole line over on Enter. That buffer is
fixed. On this machine:

```
$ python -c "import os; print(os.pathconf(0, 'PC_MAX_CANON'))"
1024
```

Once 1024 bytes are buffered without a newline, further input is discarded and
the terminal beeps. From the founder's side the prompt has hung. Nothing in
Python sees this — the bytes never arrive — so no amount of care in `ask` can
detect it, and every workaround that keeps canonical mode inherits the ceiling.
Reading multiple lines until a sentinel does not fix it either: a pasted
paragraph is one line, and one line is what the limit measures.

The only fix is to leave canonical mode, which means the program takes over
line editing: echo, backspace, arrow keys, and the rest. That is a real piece
of work and it is already written, so the fix is to depend on it.

**`prompt_toolkit` becomes a dependency.** It runs the terminal in raw mode, so
there is no kernel line buffer and no ceiling. It also implements bracketed
paste, which matters for a second reason: a terminal in raw mode without it
delivers a large paste one keypress at a time and redraws between each, which
is slow enough to look like another hang. With it, a paste arrives as one
event.

### 2.1 Where it lives

A new module, `orchestrator/prompt.py`, exposing one function:

```python
def ask_founder(question: str) -> str
```

Not in `cli.py`. That module's docstring commits it to wiring and presentation
only, and terminal mechanics are a third thing. Keeping it separate also keeps
the import out of every command that does not interview anybody.

Behaviour:

- **On a tty:** a `prompt_toolkit` session, `multiline=True`, with a key
  binding making Enter submit and Alt+Enter insert a newline. The default
  multiline binding is the reverse, which would submit on the first newline of
  a pasted paragraph — the exact input this change exists to accept. Pasted
  newlines arrive as text and never submit, because bracketed paste is a
  distinct event from a keypress.
- **Not on a tty:** read stdin directly. Tests drive the CLI through Click's
  `CliRunner`, which supplies stdin as a pipe; a prompt session there would
  fail on a terminal it cannot find. The fallback is what the test suite
  exercises today, so the existing tests keep passing unchanged.
- **Ctrl-C or Ctrl-D:** raise `Abandoned`. This is the current contract and it
  is load-bearing — an abandoned interview keeps its facts. `prompt_toolkit`
  raises `KeyboardInterrupt` and `EOFError` where Typer raised its own vendored
  `Abort`, so the translation moves here and `cli.py` stops needing to know
  which copy of Click raised what.

The prompt shows a one-line hint the first time it is used — that Enter
submits and Alt+Enter starts a new line — and not on later questions, because
a hint repeated six times reads as an instruction the founder is failing to
follow.

---

## 3. `founder reset`

Every table references `founders(id)` with `ON DELETE CASCADE`
(`migrations/001_initial.sql`), so wiping a founder is one statement and the
database enforces completeness. A hand-written list of tables to clear is a
list that goes stale the next time a table is added; the cascade cannot.

```
founder reset [--founder me] [--yes] [--onboard]
```

It counts first and shows what it is about to destroy:

```
Resetting founder 'me' deletes:
  12 profile facts
  31 conversation turns
   4 ideas
  22 evidence items
   3 decisions
   0 signals
   9 cached sources

This cannot be undone. Type the founder handle to confirm:
```

Typing the handle is the confirmation, not `y`. A `y/N` prompt on a destructive
command is answered reflexively; typing `me` requires having read which founder
is about to be deleted, which is the mistake actually worth preventing when a
handle is a flag with a default. `--yes` skips it for scripts. `--onboard`
chains straight into the interview, because starting over is one intention and
should not be two commands.

A founder with no rows is not an error: the command says there is nothing to
reset and exits zero, so a script can call it unconditionally.

### 3.1 Store surface

Two methods on the `MemoryStore` protocol, implemented by both stores:

```python
def memory_counts(self, founder_id: uuid.UUID) -> DeletedCounts
def delete_founder(self, founder_id: uuid.UUID) -> DeletedCounts
```

Two, not one, and the reason is worth recording because the first draft of this
section got it wrong. A confirmation prompt has to say what is at stake
*before* anything is destroyed, and a count taken by the delete itself is a
count that arrives too late to ask permission with. So the preview is its own
read; the delete returns what it actually removed; and a test asserts the two
agree, which is what stops them drifting.

Both take a `founder_id` rather than a handle, like every other method on the
protocol. The CLI turns the handle into an id with `ensure_founder`, as every
other command does.

`DeletedCounts` is a frozen dataclass of the seven counts with `total()` and
`lines()` on it, so the confirmation prompt and the outcome line are formatting
one object rather than two hand-kept lists.

`PostgresStore` counts in one transaction with the delete, so the number
reported is the number removed. `InMemoryStore` does the same over its lists —
including the cascade, which it must implement by hand. That asymmetry is the
point of the shared suite: the fake is only useful while it enforces what the
real store enforces, and a fake that forgets to drop a founder's evidence is a
fake that hides a bug.

---

## 4. Links, and the paste they enable

Two new opening questions, asked first, before the five that exist. Both are
fixed openers in `OPENING_QUESTIONS`, not model-generated follow-ups, so the
interview asks them whatever the model thinks. The first:

> Where do you already exist in writing? LinkedIn, GitHub, a personal site,
> anywhere you have written about what you do. Paste the URLs.

Its answer does not go to the model. URLs are extracted with a regex and stored
directly as `link` facts at confidence 1.0, sourced as stated by the founder.
Two reasons. The extraction has no judgement in it — a URL in an answer is a
URL — and a model that alters one character of a URL produces a link that
looks right and resolves to nothing, which is the kind of error nobody checks
for. It also saves a model call on the one question that cannot benefit from
one.

The run loop dispatches on the question's target kind: `LINK` goes to the
regex extractor, everything else to the model as today. One branch, chosen by
data already on the question, rather than a parallel path through the
interview.

The second is where the value is:

> Paste the text of your LinkedIn About and experience sections, or whatever
> you have written about your work. Length is fine.

That answer goes through the normal extractor, with `skill` as its target kind.
This is the question the input fix exists for: a LinkedIn About section is
routinely several kilobytes, and until now the terminal would have swallowed
it.

Either is skippable like any other — a blank answer moves on without a model
call, which is the existing behaviour and needs no change. A founder who gives
no links is still asked for the paste, because a founder without a LinkedIn may
still have written something.

Seven openers against a `DEFAULT_MAX_QUESTIONS` of 12 leaves five follow-ups
where there were seven. The ceiling exists because long interviews get
abandoned, and two of the questions it now spends are the two most likely to
produce specifics, so the ceiling stays where it is rather than growing to
protect a follow-up budget.

### 4.1 `FactKind.LINK`

Added to the enum with a glossary entry, since `FACT_KIND_GLOSSARY` is what
every schema shows the model and five bare enum values were already
demonstrated to be too few. It is not volatile: a URL does not go stale on a
90-day timer the way runway does.

The first draft left `link` out of the glossary, on the reasoning that no model
is ever asked for one. An existing test refused it, and was right to: the enum
is what the model sees whether or not onboarding uses it that way, and an
undefined choice sitting among defined ones is precisely the bug the glossary
was written to fix. So it is defined, and the definition says the only thing
worth saying — copy a URL the founder gave, never construct one.

`profile_facts.kind` carries a CHECK constraint naming the five kinds, so this
needs `migrations/003_link_facts.sql`. Migrations after the first must be
idempotent — `migrate.py` baselines 001 and replays the rest, so 003 will be
applied to databases that already have it — which means dropping the
constraint `IF EXISTS` before adding it back, rather than `ADD CONSTRAINT`
alone.

Two effects worth naming. Retrieval's supersede rule treats two similar facts
of one kind as the same fact, so re-running onboarding with a changed LinkedIn
URL replaces the old one and two different platforms coexist — which is the
behaviour wanted, arrived at for free. And link facts enter the memory slice
like any other fact; they are short, and the slice is scored by relevance, so
they cost little and occasionally earn their place when an agent should point
at the founder's own writing.

---

## 5. Testing

Tier 1, no model and no network:

- An answer of 4KB survives `ask_founder` unchanged through the non-tty path.
- The tty path is constructed and its key bindings asserted — Enter accepts,
  Alt+Enter inserts a newline — using `prompt_toolkit`'s pipe input, which is
  what it provides for exactly this.
- `KeyboardInterrupt` and `EOFError` from the underlying read both surface as
  `Abandoned`, and an interview abandoned at question three keeps its first two
  answers' facts.
- URLs are extracted from a messy answer — trailing punctuation, several per
  line, prose between them — and a non-URL answer yields no link facts and no
  model call.
- `reset` refuses to delete when the typed handle does not match, deletes when
  it does, and reports zeros for an unknown founder without failing.
- `reset --onboard` runs the interview after deleting.

Under a real pty, outside pytest, because the bug is a property of terminals
and no test that pipes stdin can see it: a 5KB bracketed paste reaches the
interview whole and its URL is stored. The same script against `typer.prompt`
hangs without ever receiving a line, which is the founder's report reproduced.

Store suite (`-m db`, needs `docker compose up -d`), against both stores:

- `delete_founder` removes facts, turns, ideas, evidence, decisions, signals
  and sources for that founder, and removes nothing belonging to another
  founder. The tenant-isolation half is the one that matters: a cascade
  scoped wrongly is silent.
- Counts returned equal rows removed.

---

## 6. What this does not do

`reset` has no undo and takes no backup. Adding one means a place to put it,
a format, and a restore path, and the honest scope of this change is a founder
who wants their own test data gone. The confirmation is the safety, and it is
why the confirmation is a typed handle rather than a keystroke.

The paste follow-up asks for LinkedIn text but cannot verify the founder pasted
their own. Nothing in the system can, and the groundedness check already
constrains the failure that matters: facts must quote what was pasted, so a
wrong paste produces facts that are wrong about the founder rather than
invented. `founder profile` shows every fact with its source, and `reset`
exists.

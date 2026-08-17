# Design specs

The founder-agent design is one root spec plus a series of amendments. Each
amendment names the sections of the root spec it changes, in its own front
matter, so the root spec's section numbering is stable and worth relying on.

## Root

| Document | Covers |
|---|---|
| [`2026-08-15-founder-agent-design.md`](2026-08-15-founder-agent-design.md) | The whole system: architecture (§2), founder memory (§3), the seven specialists (§4), model layer (§5), eval suite (§6), milestones M0–M4 (§7), risks (§8), open questions (§9), decisions (§10). |
| [`2026-08-15-founder-agent-status.md`](2026-08-15-founder-agent-status.md) | What has actually been built, keyed to the root spec's section numbers: current model resolution, per-milestone narrowings, and the live-run failures at M3 and M4. |

## Amendments

| Document | Amends | Subject |
|---|---|---|
| [`2026-08-16-langfuse-observability-design.md`](2026-08-16-langfuse-observability-design.md) | §2, §5, §8 | Tracing behind a `telemetry/` port; no-op by default, never required, never able to take down a run. |
| [`2026-08-16-onboarding-input-and-reset-design.md`](2026-08-16-onboarding-input-and-reset-design.md) | §3, §9.1 | Long answers in the interview, `founder reset`, and `FactKind.LINK`. |
| [`2026-08-17-pitch-research-design.md`](2026-08-17-pitch-research-design.md) | §3, §4.1, §4.2, §4.3 (declared as "extends") | Sourced market sizing and funding figures, the `market` fact, and the Pitch specialist. Numbers its own sections `P1`–`P11`. |

## Plans

| Document | Implements |
|---|---|
| [`../plans/2026-08-17-pitch-research.md`](../plans/2026-08-17-pitch-research.md) | `2026-08-17-pitch-research-design.md` |

## Conventions

- Specs are named `YYYY-MM-DD-<topic>-design.md`.
- An amendment names the root-spec sections it touches in its own front matter,
  and does not renumber anything in the root spec. Two say `**Amends:**`; the
  pitch spec says "Extends" in prose instead.
- A spec that adds many sections numbers them with a prefix — the pitch spec
  uses `P1`–`P11` — so its cross-references never collide with the root spec's
  `§1`–`§10`.
- Design and build status live in separate files. A spec says what the system
  should be; the status document says what it currently is. When a live run
  teaches a general rule, the rule moves into the design and the incident stays
  in the status document.

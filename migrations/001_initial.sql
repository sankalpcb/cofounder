-- Founder Agent — initial schema. See spec section 3.
--
-- founder_id is on every table from the first migration: retrofitting
-- multi-tenancy is a rewrite, adding it now costs one column.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE founders (
    id          uuid PRIMARY KEY,
    handle      text NOT NULL UNIQUE,
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- Fetched pages. Cached text is what makes tier-3 groundedness checkable
-- without a judge: the eval asserts a citation's quote appears in body.
CREATE TABLE sources (
    id            uuid PRIMARY KEY,
    founder_id    uuid NOT NULL REFERENCES founders(id) ON DELETE CASCADE,
    url           text NOT NULL,
    title         text,
    body          text NOT NULL,
    content_hash  text NOT NULL,
    fetched_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX sources_founder_idx ON sources (founder_id);
CREATE UNIQUE INDEX sources_dedup_idx ON sources (founder_id, content_hash);

-- Slowly-changing facts about the founder. The source of non-genericity:
-- every Ideation proposal must cite a row here.
CREATE TABLE profile_facts (
    id          uuid PRIMARY KEY,
    founder_id  uuid NOT NULL REFERENCES founders(id) ON DELETE CASCADE,
    kind        text NOT NULL
                CHECK (kind IN ('skill', 'network', 'capital', 'obsession', 'constraint')),
    value       text NOT NULL,
    confidence  real NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    -- 'stated_by_founder' | 'inferred:<agent>' | a url
    source      text NOT NULL,
    observed_at timestamptz NOT NULL DEFAULT now(),
    -- "has 6 months runway" is true in March and dangerous in September.
    stale_after timestamptz,
    embedding   vector(1536)
);
CREATE INDEX profile_facts_founder_idx ON profile_facts (founder_id, kind);

-- Inferred facts are capped at confidence 0.7; only founder statements exceed it.
ALTER TABLE profile_facts ADD CONSTRAINT profile_facts_inference_confidence_cap
    CHECK (source NOT LIKE 'inferred:%' OR confidence <= 0.7);

CREATE TABLE ideas (
    id          uuid PRIMARY KEY,
    founder_id  uuid NOT NULL REFERENCES founders(id) ON DELETE CASCADE,
    title       text NOT NULL,
    one_liner   text NOT NULL,
    status      text NOT NULL
                CHECK (status IN ('exploring', 'validating', 'active', 'killed')),
    kill_reason text,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX ideas_founder_idx ON ideas (founder_id, status);

-- A killed idea must say why: kill reasons are what stop the system
-- re-proposing dead ideas six weeks later.
ALTER TABLE ideas ADD CONSTRAINT ideas_killed_requires_reason
    CHECK (status <> 'killed' OR kill_reason IS NOT NULL);

-- Individual claims for/against an idea. direction x strength is what lets
-- the Critic compute a real scorecard rather than a vibe.
CREATE TABLE evidence (
    id          uuid PRIMARY KEY,
    founder_id  uuid NOT NULL REFERENCES founders(id) ON DELETE CASCADE,
    idea_id     uuid NOT NULL REFERENCES ideas(id) ON DELETE CASCADE,
    claim       text NOT NULL,
    direction   text NOT NULL CHECK (direction IN ('supports', 'refutes', 'neutral')),
    strength    text NOT NULL CHECK (strength IN ('anecdote', 'signal', 'proof')),
    source_id   uuid REFERENCES sources(id) ON DELETE SET NULL,
    gathered_by text NOT NULL,
    gathered_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX evidence_idea_idx ON evidence (idea_id, direction);

CREATE TABLE decisions (
    id            uuid PRIMARY KEY,
    founder_id    uuid NOT NULL REFERENCES founders(id) ON DELETE CASCADE,
    idea_id       uuid REFERENCES ideas(id) ON DELETE CASCADE,
    decision      text NOT NULL,
    rationale     text NOT NULL,
    made_at       timestamptz NOT NULL DEFAULT now(),
    revisit_after timestamptz
);
CREATE INDEX decisions_founder_idx ON decisions (founder_id);

CREATE TABLE conversations (
    id          uuid PRIMARY KEY,
    founder_id  uuid NOT NULL REFERENCES founders(id) ON DELETE CASCADE,
    role        text NOT NULL CHECK (role IN ('founder', 'agent')),
    agent       text,
    body        text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    embedding   vector(1536)
);
CREATE INDEX conversations_founder_idx ON conversations (founder_id, created_at DESC);

-- Signal Scout's working set (built at M4; table exists from M0 because
-- retrofitting it later is awkward and the column cost now is zero).
CREATE TABLE signals (
    id            uuid PRIMARY KEY,
    founder_id    uuid NOT NULL REFERENCES founders(id) ON DELETE CASCADE,
    kind          text NOT NULL CHECK (kind IN (
                      'regulatory', 'platform', 'cost_curve', 'incumbent_failure',
                      'consolidation', 'demand_spike', 'capital')),
    summary       text NOT NULL,
    source_id     uuid REFERENCES sources(id) ON DELETE SET NULL,
    content_hash  text NOT NULL,
    fit_score     real NOT NULL CHECK (fit_score >= 0 AND fit_score <= 1),
    status        text NOT NULL CHECK (status IN ('detected', 'suppressed', 'surfaced')),
    detected_at   timestamptz NOT NULL DEFAULT now(),
    surfaced_at   timestamptz
);
-- Dedup: the same change event never surfaces twice.
CREATE UNIQUE INDEX signals_dedup_idx ON signals (founder_id, content_hash);

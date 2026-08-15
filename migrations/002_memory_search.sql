-- M1 — retrieval support. See spec section 3, "Memory slice".
--
-- Semantic recall needs an embedder, and the provider serving the muse-spark
-- models has none today (GET /v1/models returns three chat models). The
-- embedding columns therefore stay empty and retrieval's lexical leg does the
-- work, which Postgres does properly with a generated tsvector rather than
-- with LIKE. When an embedder exists the semantic leg is added beside this,
-- not instead of it — hybrid retrieval was always both.
--
-- Written idempotently because docker-entrypoint-initdb.d applies this file on
-- a fresh volume and `founder migrate` applies it to a database that already
-- has 001.

ALTER TABLE profile_facts
    ADD COLUMN IF NOT EXISTS search tsvector
    GENERATED ALWAYS AS (to_tsvector('english', value)) STORED;
CREATE INDEX IF NOT EXISTS profile_facts_search_idx ON profile_facts USING gin (search);

ALTER TABLE conversations
    ADD COLUMN IF NOT EXISTS search tsvector
    GENERATED ALWAYS AS (to_tsvector('english', body)) STORED;
CREATE INDEX IF NOT EXISTS conversations_search_idx ON conversations USING gin (search);

-- Decisions carry an expiry so stale assumptions can be surfaced rather than
-- silently outliving the reasoning behind them.
CREATE INDEX IF NOT EXISTS decisions_revisit_idx ON decisions (founder_id, revisit_after)
    WHERE revisit_after IS NOT NULL;

-- Evidence is read per idea, but also per founder when scoring a whole book.
CREATE INDEX IF NOT EXISTS evidence_founder_idx ON evidence (founder_id, gathered_at DESC);

-- One row per idea per founder. Recording an idea is idempotent because the
-- orchestrator attaches research to an idea by name, and a second run on the
-- same topic must extend that idea's evidence rather than fork a twin whose
-- evidence is split across two rows nobody compares.
CREATE UNIQUE INDEX IF NOT EXISTS ideas_title_idx ON ideas (founder_id, lower(title));

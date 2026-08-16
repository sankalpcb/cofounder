-- Adds the `link` fact kind: where the founder already exists in writing.
--
-- Idempotent, as every migration after 001 must be. `migrate.py` baselines the
-- first migration and replays the rest, so this runs again on databases that
-- already have it: dropping the constraint before adding it back is what makes
-- the second run a no-op rather than a duplicate-object error.

ALTER TABLE profile_facts DROP CONSTRAINT IF EXISTS profile_facts_kind_check;

ALTER TABLE profile_facts ADD CONSTRAINT profile_facts_kind_check
    CHECK (kind IN ('skill', 'network', 'capital', 'obsession', 'constraint', 'link'));

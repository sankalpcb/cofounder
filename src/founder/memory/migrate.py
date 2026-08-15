"""Apply pending migrations to a database that may already be running.

``docker compose up`` applies ``migrations/`` only when the volume is empty, so
a database created before a migration was written never sees it. That is the
normal case here — M0's schema is already live — and it is why applying
migrations is a command rather than a container detail.

Two rules keep this honest:

- Applied files are recorded, so re-running is free.
- A database that already has M0's schema but no ledger is *baselined*: the
  first migration is recorded as applied rather than re-run. Re-running it
  would fail on the first CREATE TABLE and leave the operator guessing whether
  their data was at risk.

Baselining covers the *first* migration only, which makes idempotence a rule
for every migration after it: write each one so applying it twice is a no-op.
A fresh volume has the container entrypoint apply every file in ``migrations/``
without writing a ledger, so the next ``founder migrate`` baselines 001 and
replays the rest. 002 survives that because it says ``IF NOT EXISTS`` on every
statement. A migration that does not will fail the first time someone runs the
documented ``compose up`` then ``founder migrate`` sequence.
"""

from dataclasses import dataclass
from pathlib import Path

def _migrations_dir() -> Path:
    """Where the .sql files live: beside the source tree, else the working dir.

    The second case is an installed package, where the repo layout is gone but
    the operator still runs the command from a checkout.
    """
    beside_source = Path(__file__).resolve().parents[3] / "migrations"
    return beside_source if beside_source.is_dir() else Path.cwd() / "migrations"


MIGRATIONS_DIR = _migrations_dir()

#: Present iff the first migration has run. Used only to baseline a database
#: created before this ledger existed.
_BASELINE_TABLE = "founders"

_LEDGER = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    filename   text PRIMARY KEY,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""


@dataclass(frozen=True)
class MigrationResult:
    applied: list[str]
    baselined: list[str]
    already_applied: list[str]

    def summary(self) -> str:
        parts = []
        if self.baselined:
            parts.append(f"baselined {len(self.baselined)} (schema already present)")
        if self.applied:
            parts.append("applied " + ", ".join(self.applied))
        if not self.applied and not self.baselined:
            parts.append(f"nothing to do ({len(self.already_applied)} already applied)")
        return "; ".join(parts)


def migration_files(directory: Path = MIGRATIONS_DIR) -> list[Path]:
    """Every .sql file, in filename order. Numbering is the ordering contract."""
    return sorted(directory.glob("*.sql"))


def migrate(database_url: str, *, directory: Path = MIGRATIONS_DIR) -> MigrationResult:
    import psycopg

    files = migration_files(directory)
    applied: list[str] = []
    baselined: list[str] = []
    already: list[str] = []

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            cur.execute(_LEDGER)
            cur.execute("SELECT filename FROM schema_migrations")
            done = {row[0] for row in cur.fetchall()}

            cur.execute("SELECT to_regclass(%s) IS NOT NULL", (_BASELINE_TABLE,))
            schema_exists = cur.fetchone()[0]
        conn.commit()

        for path in files:
            if path.name in done:
                already.append(path.name)
                continue

            # An empty ledger against a populated schema means M0 was applied
            # by the container's entrypoint. Record it, do not replay it.
            if schema_exists and not done and path is files[0]:
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO schema_migrations (filename) VALUES (%s)", (path.name,)
                    )
                conn.commit()
                baselined.append(path.name)
                continue

            with conn.cursor() as cur:
                cur.execute(path.read_text())
                cur.execute("INSERT INTO schema_migrations (filename) VALUES (%s)", (path.name,))
            conn.commit()
            applied.append(path.name)

    return MigrationResult(applied=applied, baselined=baselined, already_applied=already)

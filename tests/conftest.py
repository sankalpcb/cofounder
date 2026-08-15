"""Load .env for tests that need real credentials or a database.

Only the ``db`` and ``live`` tiers read anything from here; tiers 1-3 run with
an empty environment by design.
"""

import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def _load_env_file() -> None:
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        # A real exported variable wins over the file, so a one-off override on
        # the command line does what it looks like it does.
        os.environ.setdefault(key.strip(), value.strip())


_load_env_file()

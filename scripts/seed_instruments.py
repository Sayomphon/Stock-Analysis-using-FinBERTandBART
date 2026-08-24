"""scripts/seed_instruments.py — seed the instrument table from universe.yaml.

Idempotent (DB-014): re-running updates the business attributes of existing
active rows and never changes their UUIDs — tickers are mutable attributes,
not identity (D-004). Reads ``DATABASE_URL_POOLED`` (or, when only that is
set, ``DATABASE_URL_DIRECT``); see `scripts/dev_db.sh url` for a local
database.

Usage
-----
    python scripts/seed_instruments.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from sqlalchemy.orm import Session  # noqa: E402

from core.policies import Universe, load_universe  # noqa: E402
from infra.db import create_app_engine  # noqa: E402
from infra.repositories import InstrumentRepository  # noqa: E402


def seed(session: Session, universe: Universe) -> tuple[int, int]:
    """Upsert every universe instrument; returns ``(created, updated)``."""
    repository = InstrumentRepository(session)
    created = updated = 0
    for instrument in universe.instruments:
        _, was_created = repository.upsert(instrument)
        if was_created:
            created += 1
        else:
            updated += 1
    return created, updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.parse_args(argv)

    url = os.environ.get("DATABASE_URL_POOLED") or os.environ.get("DATABASE_URL_DIRECT")
    if not url:
        print(
            "set DATABASE_URL_POOLED (or DATABASE_URL_DIRECT); "
            "see `scripts/dev_db.sh url`",
            file=sys.stderr,
        )
        return 2

    universe = load_universe()
    engine = create_app_engine(url)
    try:
        with Session(engine) as session, session.begin():
            created, updated = seed(session, universe)
    finally:
        engine.dispose()
    print(f"{universe.version}: {created} created, {updated} updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

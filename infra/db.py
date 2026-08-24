"""infra/db.py — engine and session factories for the V2 database.

App/worker traffic uses ``DATABASE_URL_POOLED``; Alembic uses
``DATABASE_URL_DIRECT`` (plan §10.1, ENV-008 — never the other way around).
URLs come from the environment only; this module embeds no credentials and
offers no SQLite fallback, because enum, constraint and ``SKIP LOCKED``
behaviour must match production PostgreSQL.
"""

from __future__ import annotations

import os

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

POOLED_URL_VAR = "DATABASE_URL_POOLED"


def psycopg_url(url: str) -> str:
    """Normalise a ``postgresql://`` URL to the psycopg v3 dialect."""
    return url.replace("postgresql://", "postgresql+psycopg://", 1)


def pooled_url_from_env() -> str:
    """Return ``DATABASE_URL_POOLED`` or raise with a setup hint."""
    try:
        return os.environ[POOLED_URL_VAR]
    except KeyError as err:
        raise RuntimeError(
            f"{POOLED_URL_VAR} is not set; see `scripts/dev_db.sh url` for a "
            "local database or DECISIONS.md D-005 for Neon."
        ) from err


def create_app_engine(url: str | None = None) -> Engine:
    """Build the app/worker engine from ``url`` or the pooled env URL.

    ``pool_pre_ping`` revalidates connections because serverless PostgreSQL
    (Neon) closes idle ones; sizes stay small — each Fly machine holds its
    own pool and the pooler multiplexes behind it.
    """
    return create_engine(
        psycopg_url(url if url is not None else pooled_url_from_env()),
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Session factory for repositories; callers own the transaction.

    ``expire_on_commit=False`` keeps returned rows readable after commit
    without re-querying — repositories return plain ORM objects.
    """
    return sessionmaker(bind=engine, expire_on_commit=False)

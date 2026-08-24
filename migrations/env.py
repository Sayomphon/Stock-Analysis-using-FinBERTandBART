"""migrations/env.py — Alembic environment for the V2 database.

Connects with the DIRECT (non-pooled) URL only: Neon's transaction pooler
rejects some DDL, and migrations must never share the app's pooled
connections (plan §10.1, ENV-008). The URL comes from the environment so no
credential is ever tracked. ``alembic upgrade head --sql`` (offline mode)
renders SQL without connecting.
"""

from __future__ import annotations

import os

from alembic import context
from sqlalchemy import create_engine, pool

from infra.models import Base

target_metadata = Base.metadata


def _direct_url() -> str:
    """Return ``DATABASE_URL_DIRECT`` normalised to the psycopg v3 dialect."""
    try:
        url = os.environ["DATABASE_URL_DIRECT"]
    except KeyError as err:
        raise RuntimeError(
            "DATABASE_URL_DIRECT is not set. Migrations require the direct "
            "(non-pooled) connection string; see `scripts/dev_db.sh url`."
        ) from err
    return url.replace("postgresql://", "postgresql+psycopg://", 1)


def run_migrations_offline() -> None:
    context.configure(
        url=_direct_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(_direct_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

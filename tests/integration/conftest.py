"""tests/integration/conftest.py — real-PostgreSQL fixtures (Week 2).

The whole suite skips unless ``DATABASE_URL_TEST`` is set — enum, constraint
and locking semantics must come from real PostgreSQL, never SQLite (plan
§10.1). Setup is destructive (``DROP SCHEMA public CASCADE`` before
migrating), so the fixture refuses any database whose name does not end in
``_test``. Each test runs inside a connection-level transaction that rolls
back at teardown; ``session.commit()`` inside a test only releases a
savepoint, so tests stay isolated even when they exercise commits.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from datetime import date
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.orm import Session

from infra import models as orm
from infra.db import psycopg_url

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="session")
def database_url() -> str:
    url = os.environ.get("DATABASE_URL_TEST")
    if not url:
        pytest.skip("DATABASE_URL_TEST is not set (see `scripts/dev_db.sh url`)")
    database = sa.engine.make_url(url).database or ""
    if not database.endswith("_test"):
        pytest.fail(
            f"refusing destructive tests on {database!r}: "
            "the database name must end with _test"
        )
    return url


@pytest.fixture(scope="session")
def alembic_config(database_url: str) -> Config:
    config = Config(str(REPO / "alembic.ini"))
    config.set_main_option("script_location", str(REPO / "migrations"))
    config.set_main_option("prepend_sys_path", str(REPO))
    # migrations/env.py reads the direct URL from the environment; within the
    # test process the test database is that URL.
    os.environ["DATABASE_URL_DIRECT"] = database_url
    return config


@pytest.fixture(scope="session")
def engine(database_url: str, alembic_config: Config) -> Iterator[sa.Engine]:
    engine = sa.create_engine(psycopg_url(database_url))
    with engine.begin() as connection:
        connection.execute(sa.text("DROP SCHEMA public CASCADE"))
        connection.execute(sa.text("CREATE SCHEMA public"))
    command.upgrade(alembic_config, "head")
    yield engine
    engine.dispose()


@pytest.fixture
def db_session(engine: sa.Engine) -> Iterator[Session]:
    with engine.connect() as connection:
        transaction = connection.begin()
        session = Session(bind=connection, join_transaction_mode="create_savepoint")
        try:
            yield session
        finally:
            session.close()
            transaction.rollback()


@pytest.fixture
def instrument_id(db_session: Session) -> uuid.UUID:
    """One committed instrument row for FK-bearing tests."""
    row = orm.Instrument(
        ticker="TST",
        mic="XNAS",
        exchange="Nasdaq",
        company_name="Test Instrument Inc.",
        cik="0000000001",
        currency="USD",
        timezone="America/New_York",
        fiscal_year_end_month=12,
        active_from=date(2026, 1, 1),
    )
    db_session.add(row)
    db_session.commit()
    return row.id

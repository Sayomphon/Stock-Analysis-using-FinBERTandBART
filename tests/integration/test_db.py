"""Engine/session factory wiring in infra/db.py (ENV-007/ENV-008 plumbing)."""

from __future__ import annotations

import pytest
import sqlalchemy as sa

from infra.db import create_app_engine, create_session_factory, pooled_url_from_env


def test_app_engine_and_session_factory_connect(database_url: str) -> None:
    engine = create_app_engine(database_url)
    try:
        factory = create_session_factory(engine)
        with factory() as session:
            assert session.execute(sa.text("SELECT 1")).scalar_one() == 1
    finally:
        engine.dispose()


def test_pooled_url_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, database_url: str
) -> None:
    monkeypatch.setenv("DATABASE_URL_POOLED", database_url)
    assert pooled_url_from_env() == database_url


def test_missing_pooled_url_fails_with_setup_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL_POOLED", raising=False)
    with pytest.raises(RuntimeError, match="DATABASE_URL_POOLED"):
        pooled_url_from_env()

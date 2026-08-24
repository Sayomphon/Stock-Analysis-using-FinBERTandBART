"""Alembic migration behaviour on real PostgreSQL (DB-001, DB-002, DB-013).

Covers: exactly one head, upgrade creates every table, the downgrade path
removes everything it created (including enum types), and the ORM mirror in
infra/models.py does not drift from the migrated schema.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

from infra.models import Base

EXPECTED_TABLES = {
    "instrument",
    "source_document",
    "source_document_raw",
    "analysis_run",
    "finding",
    "job",
    "review",
    "analysis_checkpoint",
    "usage_bucket",
}

ENUM_TYPES = {
    "source_type",
    "analysis_status",
    "stance",
    "verification_status",
    "match_method",
    "finding_direction",
    "finding_materiality",
    "dedup_class",
    "job_status",
    "review_verdict",
}


def _table_names(engine: sa.Engine) -> set[str]:
    return set(sa.inspect(engine).get_table_names())


def _enum_names(engine: sa.Engine) -> set[str]:
    with engine.connect() as connection:
        rows = connection.execute(
            sa.text("SELECT typname FROM pg_type WHERE typtype = 'e'")
        )
        return {row[0] for row in rows}


def test_exactly_one_migration_head(alembic_config: Config) -> None:
    heads = ScriptDirectory.from_config(alembic_config).get_heads()
    assert heads == ["0002"]


def test_upgrade_head_creates_every_table(engine: sa.Engine) -> None:
    assert EXPECTED_TABLES | {"alembic_version"} <= _table_names(engine)
    assert _enum_names(engine) >= ENUM_TYPES


def test_downgrade_to_base_removes_everything_then_upgrade_restores(
    engine: sa.Engine, alembic_config: Config
) -> None:
    command.downgrade(alembic_config, "base")
    try:
        assert _table_names(engine) == {"alembic_version"}
        assert _enum_names(engine) == set()
    finally:
        command.upgrade(alembic_config, "head")
    assert _table_names(engine) >= EXPECTED_TABLES


def test_orm_mirror_matches_migrated_schema(engine: sa.Engine) -> None:
    """infra/models.py must describe exactly the columns the migrations built."""
    inspector = sa.inspect(engine)
    orm_tables = {table.name for table in Base.metadata.sorted_tables}
    assert orm_tables == EXPECTED_TABLES

    for table in Base.metadata.sorted_tables:
        db_columns = {
            column["name"]: column for column in inspector.get_columns(table.name)
        }
        assert set(db_columns) == {column.name for column in table.columns}, (
            f"column drift in {table.name}"
        )
        for column in table.columns:
            assert db_columns[column.name]["nullable"] == column.nullable, (
                f"nullability drift on {table.name}.{column.name}"
            )

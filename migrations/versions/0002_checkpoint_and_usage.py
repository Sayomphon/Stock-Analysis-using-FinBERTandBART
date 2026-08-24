"""checkpoint persistence and usage accounting — decisions D-007 and D-008

``analysis_checkpoint`` (D-007) is append-only: each pipeline step writes a
new row and nothing ever updates one, so a resume can replay from the last
trusted state. ``run_id`` deliberately has no foreign key — like ``job.run_id``
it carries the pre-generated run id while the ``analysis_run`` row is only
written when the analysis completes.

``usage_bucket`` (D-008) stores per-subject daily quota and budget counters in
PostgreSQL (fewer moving parts than Redis for the MVP) and is incremented with
``INSERT .. ON CONFLICT DO UPDATE`` so it stays correct across app instances.

Revision ID: 0002
Revises: 0001
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ------------------------------------------------ analysis_checkpoint ----
    op.create_table(
        "analysis_checkpoint",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "seq",
            sa.BigInteger,
            sa.Identity(always=True),
            nullable=False,
            comment="Monotonic append order. created_at cannot break ties: "
            "now() is fixed per transaction, so several checkpoints of "
            "one transaction share a timestamp.",
        ),
        sa.Column(
            "step_name",
            sa.Text,
            nullable=False,
            comment="Pipeline step that produced this state, e.g. evidence_pack.",
        ),
        sa.Column(
            "state_version",
            sa.Integer,
            nullable=False,
            comment="Version of the State schema; a resume must refuse a "
            "version it does not understand.",
        ),
        sa.Column("attempt", sa.Integer, nullable=False, server_default="0"),
        sa.Column(
            "state",
            postgresql.JSONB,
            nullable=False,
            comment="Serialised State. References documents by id — never "
            "embeds raw/licensed text, so the purge policy on "
            "source_document_raw stays enforceable.",
        ),
        sa.Column(
            "state_hash",
            sa.String(64),
            nullable=False,
            comment="sha256 of the canonical state serialisation; a resume "
            "verifies it before trusting the payload.",
        ),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint(
            "run_id", "step_name", "attempt", name="uq_checkpoint_step_attempt"
        ),
    )
    op.create_index(
        "ix_checkpoint_run",
        "analysis_checkpoint",
        ["run_id", sa.text("seq DESC")],
    )

    # ------------------------------------------------------- usage_bucket ----
    op.create_table(
        "usage_bucket",
        sa.Column(
            "bucket_key",
            sa.Text,
            nullable=False,
            comment="Quota subject, e.g. session:<id> or ip:<addr>.",
        ),
        sa.Column("bucket_date", sa.Date, nullable=False),
        sa.Column("request_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("cost_usd", sa.Numeric(10, 6), nullable=False, server_default="0"),
        sa.Column(
            "updated_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("bucket_key", "bucket_date", name="pk_usage_bucket"),
        sa.CheckConstraint("request_count >= 0", name="ck_usage_requests_non_negative"),
        sa.CheckConstraint("cost_usd >= 0", name="ck_usage_cost_non_negative"),
    )


def downgrade() -> None:
    op.drop_table("usage_bucket")
    op.drop_table("analysis_checkpoint")

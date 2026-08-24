"""infra/models.py — SQLAlchemy ORM mirror of the V2 database schema.

One class per table of migrations/versions 0001 and 0002. The migrations are
the authoritative DDL (and carry the full column commentary); this module is
the typed runtime view, and the integration suite asserts the two do not
drift. Enum columns reuse the closed vocabularies of core/models.py; the
vocabularies that exist only at the persistence layer (job queue, review)
are defined here. ``create_type=False`` on every ENUM: only migrations
create or drop database types.

No behaviour lives here. Decision logic belongs to core/ and access patterns
to infra/repositories.py.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from core.models import (
    AnalysisStatus,
    DedupClass,
    Direction,
    MatchMethod,
    Materiality,
    SourceType,
    Stance,
    VerificationStatus,
)


class JobStatus(StrEnum):
    """Queue lifecycle of a job row."""

    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    DEAD_LETTER = "DEAD_LETTER"


class ReviewVerdict(StrEnum):
    """Human/golden review outcome for a run or a finding."""

    GOOD = "GOOD"
    WRONG_READ = "WRONG_READ"
    MISSED_INFO = "MISSED_INFO"
    OVERREACH = "OVERREACH"
    FALSE_REJECTION = "FALSE_REJECTION"


def _enum(enum_cls: type[StrEnum], name: str) -> postgresql.ENUM:
    return postgresql.ENUM(enum_cls, name=name, create_type=False)


class Base(DeclarativeBase):
    """Declarative base with the project-wide column type mapping."""

    type_annotation_map = {  # noqa: RUF012 — SQLAlchemy contract, not mutated
        str: sa.Text(),
        datetime: sa.TIMESTAMP(timezone=True),
        uuid.UUID: postgresql.UUID(as_uuid=True),
        dict[str, Any]: postgresql.JSONB(),
    }


class Instrument(Base):
    """instrument — master row; its UUID is the only FK used anywhere."""

    __tablename__ = "instrument"
    __table_args__ = (
        sa.Index(
            "uq_instrument_active",
            "mic",
            "ticker",
            unique=True,
            postgresql_where=sa.text("active_to IS NULL"),
        ),
        sa.Index("ix_instrument_cik", "cik"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True, server_default=sa.text("gen_random_uuid()")
    )
    ticker: Mapped[str]
    mic: Mapped[str] = mapped_column(sa.String(4))
    exchange: Mapped[str]
    company_name: Mapped[str]
    cik: Mapped[str | None] = mapped_column(sa.String(10))
    figi: Mapped[str | None] = mapped_column(sa.String(12))
    currency: Mapped[str] = mapped_column(sa.String(3))
    timezone: Mapped[str]
    fiscal_year_end_month: Mapped[int | None] = mapped_column(sa.SmallInteger)
    active_from: Mapped[date]
    active_to: Mapped[date | None]
    created_at: Mapped[datetime] = mapped_column(server_default=sa.text("now()"))


class SourceDocument(Base):
    """source_document — immutable provenance metadata of one snapshot."""

    __tablename__ = "source_document"
    __table_args__ = (
        sa.UniqueConstraint(
            "content_hash", "document_version", name="uq_document_hash_version"
        ),
        sa.Index(
            "ix_doc_instrument_seen",
            "instrument_id",
            sa.text("first_seen_at DESC"),
        ),
        sa.Index("ix_doc_dedup_group", "dedup_group_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True, server_default=sa.text("gen_random_uuid()")
    )
    instrument_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("instrument.id", ondelete="RESTRICT")
    )
    source_type: Mapped[SourceType] = mapped_column(_enum(SourceType, "source_type"))
    canonical_url: Mapped[str | None]
    publisher: Mapped[str | None]
    language: Mapped[str] = mapped_column(sa.String(8), server_default="en")
    title: Mapped[str | None]
    summary: Mapped[str | None]
    published_at: Mapped[datetime | None]
    first_seen_at: Mapped[datetime]
    retrieved_at: Mapped[datetime]
    data_period: Mapped[str | None]
    document_version: Mapped[int] = mapped_column(server_default="1")
    content_hash: Mapped[str] = mapped_column(sa.String(64))
    accession_no: Mapped[str | None]
    license_policy: Mapped[str]
    full_text_allowed: Mapped[bool] = mapped_column(server_default=sa.text("false"))
    retention_days: Mapped[int | None]
    dedup_class: Mapped[DedupClass] = mapped_column(
        _enum(DedupClass, "dedup_class"), server_default="ORIGINAL"
    )
    dedup_group_id: Mapped[uuid.UUID | None]
    fetch_status: Mapped[str] = mapped_column(server_default="OK")
    provider: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(server_default=sa.text("now()"))


class SourceDocumentRaw(Base):
    """source_document_raw — licence-governed text, purgeable independently."""

    __tablename__ = "source_document_raw"
    __table_args__ = (sa.Index("ix_raw_purge_after", "purge_after"),)

    document_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("source_document.id", ondelete="CASCADE"), primary_key=True
    )
    raw_text: Mapped[str]
    char_len: Mapped[int]
    normalized_text: Mapped[str | None]
    storage_policy: Mapped[str]
    purge_after: Mapped[datetime | None]
    created_at: Mapped[datetime] = mapped_column(server_default=sa.text("now()"))


class AnalysisRun(Base):
    """analysis_run — one completed analysis with its outcome and manifest."""

    __tablename__ = "analysis_run"
    __table_args__ = (
        sa.CheckConstraint(
            "(analysis_status = 'SUCCEEDED' AND stance IS NOT NULL) OR "
            "(analysis_status <> 'SUCCEEDED' AND stance IS NULL)",
            name="ck_stance_only_when_succeeded",
        ),
        sa.CheckConstraint(
            "(analysis_status = 'SUCCEEDED') OR (reason_code IS NOT NULL)",
            name="ck_reason_code_required_on_non_success",
        ),
        sa.UniqueConstraint("request_fingerprint", name="uq_run_fingerprint"),
        sa.Index("ix_run_instrument_asof", "instrument_id", sa.text("as_of DESC")),
        sa.Index("ix_run_status", "analysis_status"),
    )

    run_id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    instrument_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("instrument.id", ondelete="RESTRICT")
    )
    as_of: Mapped[datetime]
    market_date: Mapped[date]
    analysis_status: Mapped[AnalysisStatus] = mapped_column(
        _enum(AnalysisStatus, "analysis_status")
    )
    stance: Mapped[Stance | None] = mapped_column(_enum(Stance, "stance"))
    reason_code: Mapped[str | None]
    override_reason: Mapped[str | None]
    reasoning: Mapped[str | None]
    key_risks: Mapped[dict[str, Any] | None]
    missing_info: Mapped[dict[str, Any] | None]
    change_explanation: Mapped[str | None]
    evidence_quality: Mapped[dict[str, Any] | None]
    manifest: Mapped[dict[str, Any]]
    n_findings_accepted: Mapped[int] = mapped_column(server_default="0")
    n_findings_rejected: Mapped[int] = mapped_column(server_default="0")
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    cost_usd: Mapped[Decimal | None] = mapped_column(sa.Numeric(10, 6))
    latency_ms: Mapped[int | None]
    client_idempotency_key: Mapped[str | None]
    request_fingerprint: Mapped[str]
    trigger: Mapped[str] = mapped_column(server_default="user")
    created_at: Mapped[datetime] = mapped_column(server_default=sa.text("now()"))
    completed_at: Mapped[datetime | None]


class Finding(Base):
    """finding — typed fact + labelled interpretation + verification outcome."""

    __tablename__ = "finding"
    __table_args__ = (
        sa.CheckConstraint(
            "(verification_status <> 'REJECTED') OR (reject_reason IS NOT NULL)",
            name="ck_reject_reason_required",
        ),
        sa.CheckConstraint(
            "(value IS NULL) OR (unit IS NOT NULL AND period IS NOT NULL)",
            name="ck_numeric_fact_is_typed",
        ),
        sa.UniqueConstraint("run_id", "label", name="uq_finding_label_per_run"),
        sa.Index("ix_finding_run_status", "run_id", "verification_status"),
        sa.Index(
            "ix_finding_reject",
            "reject_reason",
            "metric",
            postgresql_where=sa.text("verification_status = 'REJECTED'"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True, server_default=sa.text("gen_random_uuid()")
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("analysis_run.run_id", ondelete="CASCADE")
    )
    document_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("source_document.id", ondelete="RESTRICT")
    )
    label: Mapped[str]
    ordinal: Mapped[int]
    metric: Mapped[str | None]
    value: Mapped[Decimal | None] = mapped_column(sa.Numeric(20, 6))
    unit: Mapped[str | None]
    period: Mapped[str | None]
    comparison: Mapped[str | None]
    direction: Mapped[Direction] = mapped_column(_enum(Direction, "finding_direction"))
    materiality: Mapped[Materiality] = mapped_column(
        _enum(Materiality, "finding_materiality")
    )
    category: Mapped[str]
    statement: Mapped[str]
    claimed_quote: Mapped[str | None]
    source_text: Mapped[str | None]
    span_start: Mapped[int | None]
    span_end: Mapped[int | None]
    match_method: Mapped[MatchMethod] = mapped_column(
        _enum(MatchMethod, "match_method"), server_default="NONE"
    )
    match_score: Mapped[Decimal | None] = mapped_column(sa.Numeric(5, 2))
    verification_status: Mapped[VerificationStatus] = mapped_column(
        _enum(VerificationStatus, "verification_status")
    )
    reject_reason: Mapped[str | None]
    verification_detail: Mapped[dict[str, Any] | None]
    weight: Mapped[Decimal | None] = mapped_column(sa.Numeric(6, 4))
    retry_index: Mapped[int] = mapped_column(sa.SmallInteger, server_default="0")
    created_at: Mapped[datetime] = mapped_column(server_default=sa.text("now()"))


class Job(Base):
    """job — queue row with lease/heartbeat/retry fields for crash recovery."""

    __tablename__ = "job"
    __table_args__ = (
        sa.Index(
            "uq_job_scheduled_once",
            "instrument_id",
            "market_date",
            "schedule_name",
            "config_version",
            unique=True,
            postgresql_where=sa.text("schedule_name IS NOT NULL"),
        ),
        sa.Index(
            "ix_job_claim",
            "priority",
            "next_attempt_at",
            postgresql_where=sa.text("status = 'QUEUED'"),
        ),
        sa.Index(
            "ix_job_lease_expiry",
            "lease_expires_at",
            postgresql_where=sa.text("status = 'RUNNING'"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True, server_default=sa.text("gen_random_uuid()")
    )
    kind: Mapped[str] = mapped_column(server_default="analysis")
    # No FK: the analysis_run row is written at completion, while the job
    # (carrying the pre-generated run id) exists from enqueue.
    run_id: Mapped[uuid.UUID | None]
    instrument_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("instrument.id", ondelete="CASCADE")
    )
    payload: Mapped[dict[str, Any]]
    status: Mapped[JobStatus] = mapped_column(
        _enum(JobStatus, "job_status"), server_default="QUEUED"
    )
    priority: Mapped[int] = mapped_column(sa.SmallInteger, server_default="5")
    attempt_count: Mapped[int] = mapped_column(server_default="0")
    max_attempts: Mapped[int] = mapped_column(server_default="3")
    locked_by: Mapped[str | None]
    lease_expires_at: Mapped[datetime | None]
    heartbeat_at: Mapped[datetime | None]
    next_attempt_at: Mapped[datetime] = mapped_column(server_default=sa.text("now()"))
    last_error: Mapped[str | None]
    dead_lettered_at: Mapped[datetime | None]
    schedule_name: Mapped[str | None]
    market_date: Mapped[date | None]
    config_version: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(server_default=sa.text("now()"))
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class Review(Base):
    """review — human/golden verdict bound to a run or a finding."""

    __tablename__ = "review"
    __table_args__ = (
        sa.CheckConstraint(
            "run_id IS NOT NULL OR finding_id IS NOT NULL",
            name="ck_review_targets_something",
        ),
        sa.Index("ix_review_golden", "is_golden"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True, server_default=sa.text("gen_random_uuid()")
    )
    run_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("analysis_run.run_id", ondelete="CASCADE")
    )
    finding_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.ForeignKey("finding.id", ondelete="CASCADE")
    )
    verdict: Mapped[ReviewVerdict] = mapped_column(
        _enum(ReviewVerdict, "review_verdict")
    )
    error_class: Mapped[str | None]
    note: Mapped[str | None]
    is_golden: Mapped[bool] = mapped_column(server_default=sa.text("false"))
    golden_path: Mapped[str | None]
    reviewer: Mapped[str]
    reviewed_at: Mapped[datetime] = mapped_column(server_default=sa.text("now()"))


class AnalysisCheckpoint(Base):
    """analysis_checkpoint — append-only step state for resume (D-007).

    ``run_id`` has no FK on purpose (see migration 0002). Repositories expose
    no update or delete for this table; a new attempt appends a new row.
    """

    __tablename__ = "analysis_checkpoint"
    __table_args__ = (
        sa.UniqueConstraint(
            "run_id", "step_name", "attempt", name="uq_checkpoint_step_attempt"
        ),
        sa.Index("ix_checkpoint_run", "run_id", sa.text("seq DESC")),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True, server_default=sa.text("gen_random_uuid()")
    )
    run_id: Mapped[uuid.UUID]
    # Monotonic append order; created_at cannot break ties because now() is
    # fixed for a whole transaction.
    seq: Mapped[int] = mapped_column(sa.BigInteger, sa.Identity(always=True))
    step_name: Mapped[str]
    state_version: Mapped[int]
    attempt: Mapped[int] = mapped_column(server_default="0")
    state: Mapped[dict[str, Any]]
    state_hash: Mapped[str] = mapped_column(sa.String(64))
    created_at: Mapped[datetime] = mapped_column(server_default=sa.text("now()"))


class UsageBucket(Base):
    """usage_bucket — per-subject daily quota and budget counters (D-008)."""

    __tablename__ = "usage_bucket"
    __table_args__ = (
        sa.CheckConstraint("request_count >= 0", name="ck_usage_requests_non_negative"),
        sa.CheckConstraint("cost_usd >= 0", name="ck_usage_cost_non_negative"),
    )

    bucket_key: Mapped[str] = mapped_column(primary_key=True)
    bucket_date: Mapped[date] = mapped_column(primary_key=True)
    request_count: Mapped[int] = mapped_column(server_default="0")
    cost_usd: Mapped[Decimal] = mapped_column(sa.Numeric(10, 6), server_default="0")
    updated_at: Mapped[datetime] = mapped_column(server_default=sa.text("now()"))

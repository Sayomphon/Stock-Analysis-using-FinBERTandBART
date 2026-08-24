"""initial schema — instrument master, provenance, runs, findings, jobs

Materialised from the approved design (Redesign-v2 Appendix A). Design
invariants enforced at the database level (not just in application code),
because these are the ones that are expensive to fix later:

  1. ``instrument.id`` (UUID) is the only foreign key used anywhere.
     Tickers are reused across exchanges and change over time — never a FK.
  2. ``analysis_run`` CHECK constraint: ``stance IS NOT NULL`` if and only if
     ``analysis_status = 'SUCCEEDED'``. A provider outage can never be
     presented as a research conclusion.
  3. Raw document text lives in its own table (``source_document_raw``) so it
     can be archived or dropped per licence policy without touching the
     queries that matter.
  4. ``analysis_run.request_fingerprint`` is UNIQUE — clicking Analyze twice
     produces one run, not two.
  5. Scheduled runs are deduplicated by
     ``(instrument_id, market_date, schedule_name, config_version)`` so a
     deploy/restart cannot double-fire the scheduler.
  6. ``job`` carries lease + heartbeat + attempt columns so a worker that dies
     mid-task can be recovered by the reaper.

Requires PostgreSQL 13+ (``gen_random_uuid()``). Run with the DIRECT
(non-pooled) database URL: migrations/env.py enforces this.

Revision ID: 0001
Revises:
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def _enum(*values: str, name: str) -> postgresql.ENUM:
    # create_type=False: the upgrade/downgrade loops below are the single
    # place these types are created and dropped; otherwise op.create_table
    # would try to CREATE TYPE again (without checkfirst) and fail.
    return postgresql.ENUM(*values, name=name, create_type=False)


# --------------------------------------------------------------- enums ----
# Stable vocabularies use native enums. Anything expected to grow (reason
# codes, reject reasons, error classes) stays TEXT so it can evolve without a
# migration. Values mirror the StrEnums in core/models.py.
SOURCE_TYPE = _enum(
    "REGULATORY_FILING",  # SEC / exchange disclosure      reliability 1
    "COMPANY_IR",  # earnings release, IR page      reliability 2
    "TRANSCRIPT",  # earnings call                  reliability 3
    "LICENSED_NEWS",  # financial newswire             reliability 4
    "GENERAL_NEWS",  # reliability 5
    "ANALYST_COMMENTARY",  # reliability 6
    "MARKET_DATA",  # price / indicators
    name="source_type",
)

ANALYSIS_STATUS = _enum(
    "SUCCEEDED",
    "INSUFFICIENT",  # a valid research conclusion
    "FAILED",  # a system failure — never a research conclusion
    name="analysis_status",
)

STANCE = _enum("BULLISH", "NEUTRAL", "BEARISH", name="stance")

VERIFICATION_STATUS = _enum(
    "STRUCTURED",  # built by code from XBRL — never touched an LLM
    "NUMERIC_VERIFIED",  # passed grounding + numeric + proximity checks
    "GROUNDED",  # passed grounding only (no numeric claim)
    "REJECTED",
    name="verification_status",
)

MATCH_METHOD = _enum(
    "EXACT", "NORMALIZED", "FUZZY", "STRUCTURED", "NONE", name="match_method"
)

DIRECTION = _enum("POSITIVE", "NEGATIVE", "NEUTRAL", name="finding_direction")
MATERIALITY = _enum("HIGH", "MEDIUM", "LOW", name="finding_materiality")

DEDUP_CLASS = _enum(
    "ORIGINAL",  # first time this event was seen
    "DUPLICATE",  # same document
    "SYNDICATED",  # same event, rewritten — does NOT add source diversity
    "INDEPENDENT",  # genuinely independent corroboration
    name="dedup_class",
)

JOB_STATUS = _enum(
    "QUEUED",
    "RUNNING",
    "SUCCEEDED",
    "FAILED",
    "DEAD_LETTER",
    name="job_status",
)

REVIEW_VERDICT = _enum(
    "GOOD",
    "WRONG_READ",
    "MISSED_INFO",
    "OVERREACH",
    "FALSE_REJECTION",
    name="review_verdict",
)

ENUMS = (
    SOURCE_TYPE,
    ANALYSIS_STATUS,
    STANCE,
    VERIFICATION_STATUS,
    MATCH_METHOD,
    DIRECTION,
    MATERIALITY,
    DEDUP_CLASS,
    JOB_STATUS,
    REVIEW_VERDICT,
)


def upgrade() -> None:
    bind = op.get_bind()
    for enum in ENUMS:
        enum.create(bind, checkfirst=True)

    # ------------------------------------------------------ instrument ----
    op.create_table(
        "instrument",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("ticker", sa.Text, nullable=False),
        sa.Column(
            "mic",
            sa.String(4),
            nullable=False,
            comment="ISO 10383 market identifier code, e.g. XNAS",
        ),
        sa.Column("exchange", sa.Text, nullable=False),
        sa.Column("company_name", sa.Text, nullable=False),
        sa.Column(
            "cik",
            sa.String(10),
            nullable=True,
            comment="SEC CIK, zero-padded. NULL for non-US.",
        ),
        sa.Column("figi", sa.String(12), nullable=True),
        sa.Column("currency", sa.String(3), nullable=False),
        sa.Column(
            "timezone",
            sa.Text,
            nullable=False,
            comment="IANA tz of the listing venue, e.g. America/New_York",
        ),
        sa.Column("fiscal_year_end_month", sa.SmallInteger, nullable=True),
        sa.Column("active_from", sa.Date, nullable=False),
        sa.Column("active_to", sa.Date, nullable=True),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index(
        "uq_instrument_active",
        "instrument",
        ["mic", "ticker"],
        unique=True,
        postgresql_where=sa.text("active_to IS NULL"),
    )
    op.create_index("ix_instrument_cik", "instrument", ["cik"])

    # -------------------------------------------------- source_document ----
    op.create_table(
        "source_document",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "instrument_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("instrument.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("source_type", SOURCE_TYPE, nullable=False),
        sa.Column("canonical_url", sa.Text, nullable=True),
        sa.Column("publisher", sa.Text, nullable=True),
        sa.Column("language", sa.String(8), nullable=False, server_default="en"),
        sa.Column("title", sa.Text, nullable=True),
        sa.Column(
            "summary",
            sa.Text,
            nullable=True,
            comment="Always safe to store; full text is licence-dependent.",
        ),
        # --- point-in-time triplet: these are three different things -------
        sa.Column(
            "published_at",
            sa.TIMESTAMP(timezone=True),
            nullable=True,
            comment="When the publisher says it was published.",
        ),
        sa.Column(
            "first_seen_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            comment="When THIS system first observed it. Used for "
            "point-in-time reasoning, not published_at.",
        ),
        sa.Column("retrieved_at", sa.TIMESTAMP(timezone=True), nullable=False),
        sa.Column(
            "data_period",
            sa.Text,
            nullable=True,
            comment="Fiscal period the content is about, e.g. FY2026-Q2. "
            "Distinct from document age.",
        ),
        sa.Column(
            "document_version",
            sa.Integer,
            nullable=False,
            server_default="1",
            comment="Publishers silently edit articles; filings get amended.",
        ),
        sa.Column("content_hash", sa.String(64), nullable=False),
        sa.Column(
            "accession_no",
            sa.Text,
            nullable=True,
            comment="SEC accession number when applicable.",
        ),
        # --- licensing / storage policy ------------------------------------
        sa.Column(
            "license_policy",
            sa.Text,
            nullable=False,
            comment="Key into domain/licensing_matrix.yaml",
        ),
        sa.Column(
            "full_text_allowed",
            sa.Boolean,
            nullable=False,
            server_default=sa.text("false"),
        ),
        sa.Column("retention_days", sa.Integer, nullable=True),
        # --- dedup / independence ------------------------------------------
        sa.Column(
            "dedup_class", DEDUP_CLASS, nullable=False, server_default="ORIGINAL"
        ),
        sa.Column(
            "dedup_group_id",
            postgresql.UUID(as_uuid=True),
            nullable=True,
            comment="Documents covering the same event share a group. "
            "A group counts as ONE source, not many.",
        ),
        sa.Column("fetch_status", sa.Text, nullable=False, server_default="OK"),
        sa.Column("provider", sa.Text, nullable=False),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.UniqueConstraint(
            "content_hash", "document_version", name="uq_document_hash_version"
        ),
    )
    op.create_index(
        "ix_doc_instrument_seen",
        "source_document",
        ["instrument_id", sa.text("first_seen_at DESC")],
    )
    op.create_index("ix_doc_dedup_group", "source_document", ["dedup_group_id"])

    # ---------------------------------------------- source_document_raw ----
    # Separate table on purpose: this is the only object that grows without
    # bound, and licence policy may require deleting it while keeping metadata.
    op.create_table(
        "source_document_raw",
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("source_document.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("raw_text", sa.Text, nullable=False),
        sa.Column("char_len", sa.Integer, nullable=False),
        sa.Column(
            "normalized_text",
            sa.Text,
            nullable=True,
            comment="Cached normalisation used by the verifier so span "
            "offsets stay stable across runs.",
        ),
        sa.Column("storage_policy", sa.Text, nullable=False),
        sa.Column("purge_after", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
    )
    op.create_index("ix_raw_purge_after", "source_document_raw", ["purge_after"])

    # ------------------------------------------------------ analysis_run ----
    op.create_table(
        "analysis_run",
        sa.Column("run_id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "instrument_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("instrument.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("as_of", sa.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("market_date", sa.Date, nullable=False),
        sa.Column("analysis_status", ANALYSIS_STATUS, nullable=False),
        sa.Column("stance", STANCE, nullable=True),
        sa.Column("reason_code", sa.Text, nullable=True),
        sa.Column("override_reason", sa.Text, nullable=True),
        sa.Column("reasoning", sa.Text, nullable=True),
        sa.Column("key_risks", postgresql.JSONB, nullable=True),
        sa.Column("missing_info", postgresql.JSONB, nullable=True),
        sa.Column(
            "change_explanation",
            sa.Text,
            nullable=True,
            comment="Written by Pass C AFTER stance is locked. "
            "Pass C must never be able to modify stance.",
        ),
        sa.Column(
            "evidence_quality",
            postgresql.JSONB,
            nullable=True,
            comment="{badges:{...}, scalar:int, breakdown:{...}}",
        ),
        sa.Column(
            "manifest",
            postgresql.JSONB,
            nullable=False,
            comment="{models, prompt_versions, rubric_version, providers, "
            "config_hash, git_sha, data_timestamps}",
        ),
        sa.Column(
            "n_findings_accepted", sa.Integer, nullable=False, server_default="0"
        ),
        sa.Column(
            "n_findings_rejected", sa.Integer, nullable=False, server_default="0"
        ),
        sa.Column("input_tokens", sa.Integer, nullable=True),
        sa.Column("output_tokens", sa.Integer, nullable=True),
        sa.Column("cost_usd", sa.Numeric(10, 6), nullable=True),
        sa.Column("latency_ms", sa.Integer, nullable=True),
        sa.Column("client_idempotency_key", sa.Text, nullable=True),
        sa.Column(
            "request_fingerprint",
            sa.Text,
            nullable=False,
            comment="sha256(instrument_id | as_of_bucket | config_version "
            "| prompt_version | provider_snapshot)",
        ),
        sa.Column("trigger", sa.Text, nullable=False, server_default="user"),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("completed_at", sa.TIMESTAMP(timezone=True), nullable=True),
        # --- the contract, enforced by the database ------------------------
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
    )
    op.create_index(
        "ix_run_instrument_asof",
        "analysis_run",
        ["instrument_id", sa.text("as_of DESC")],
    )
    op.create_index("ix_run_status", "analysis_run", ["analysis_status"])

    # ----------------------------------------------------------- finding ----
    op.create_table(
        "finding",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("analysis_run.run_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("source_document.id", ondelete="RESTRICT"),
            nullable=True,
            comment="NULL only for market-data derived findings.",
        ),
        sa.Column(
            "label",
            sa.Text,
            nullable=False,
            comment="Citation handle shown to the user: F1, N3, P1",
        ),
        sa.Column("ordinal", sa.Integer, nullable=False),
        # --- FACT: verifiable by code --------------------------------------
        sa.Column("metric", sa.Text, nullable=True),
        sa.Column("value", sa.Numeric(20, 6), nullable=True),
        sa.Column(
            "unit",
            sa.Text,
            nullable=True,
            comment="percent | bps | usd | usd_mn | usd_bn | ratio | count",
        ),
        sa.Column("period", sa.Text, nullable=True, comment="e.g. FY2026-Q2"),
        sa.Column(
            "comparison",
            sa.Text,
            nullable=True,
            comment="year_over_year | quarter_over_quarter | "
            "vs_guidance | vs_prior | absolute",
        ),
        # --- INTERPRETATION: NOT verifiable by code (must be labelled) -----
        sa.Column("direction", DIRECTION, nullable=False),
        sa.Column("materiality", MATERIALITY, nullable=False),
        sa.Column("category", sa.Text, nullable=False),
        sa.Column("statement", sa.Text, nullable=False),
        # --- GROUNDING -----------------------------------------------------
        sa.Column(
            "claimed_quote",
            sa.Text,
            nullable=True,
            comment="What the LLM said it saw. Kept for diagnostics only "
            "— never shown to the user.",
        ),
        sa.Column(
            "source_text",
            sa.Text,
            nullable=True,
            comment="Re-read from the document using the resolved span. "
            "THIS is what the UI displays.",
        ),
        sa.Column("span_start", sa.Integer, nullable=True),
        sa.Column("span_end", sa.Integer, nullable=True),
        sa.Column("match_method", MATCH_METHOD, nullable=False, server_default="NONE"),
        sa.Column("match_score", sa.Numeric(5, 2), nullable=True),
        # --- VERIFICATION OUTCOME ------------------------------------------
        sa.Column("verification_status", VERIFICATION_STATUS, nullable=False),
        sa.Column("reject_reason", sa.Text, nullable=True),
        sa.Column("verification_detail", postgresql.JSONB, nullable=True),
        sa.Column(
            "weight",
            sa.Numeric(6, 4),
            nullable=True,
            comment="materiality x source_reliability x recency x "
            "verification_level, per stance_rubric §4.2",
        ),
        sa.Column("retry_index", sa.SmallInteger, nullable=False, server_default="0"),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint(
            "(verification_status <> 'REJECTED') OR (reject_reason IS NOT NULL)",
            name="ck_reject_reason_required",
        ),
        sa.CheckConstraint(
            "(value IS NULL) OR (unit IS NOT NULL AND period IS NOT NULL)",
            name="ck_numeric_fact_is_typed",
        ),
        sa.UniqueConstraint("run_id", "label", name="uq_finding_label_per_run"),
    )
    op.create_index(
        "ix_finding_run_status", "finding", ["run_id", "verification_status"]
    )
    op.create_index(
        "ix_finding_reject",
        "finding",
        ["reject_reason", "metric"],
        postgresql_where=sa.text("verification_status = 'REJECTED'"),
    )

    # --------------------------------------------------------------- job ----
    op.create_table(
        "job",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column("kind", sa.Text, nullable=False, server_default="analysis"),
        # No FK: the run row is written when the analysis completes, while the
        # job (and the pre-generated run id it carries) exists from enqueue.
        sa.Column("run_id", postgresql.UUID(as_uuid=True), nullable=True),
        sa.Column(
            "instrument_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("instrument.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("payload", postgresql.JSONB, nullable=False),
        sa.Column("status", JOB_STATUS, nullable=False, server_default="QUEUED"),
        sa.Column("priority", sa.SmallInteger, nullable=False, server_default="5"),
        sa.Column("attempt_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("max_attempts", sa.Integer, nullable=False, server_default="3"),
        # --- lease + recovery: SKIP LOCKED alone does not survive a crash ---
        sa.Column("locked_by", sa.Text, nullable=True),
        sa.Column("lease_expires_at", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("heartbeat_at", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column(
            "next_attempt_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("last_error", sa.Text, nullable=True),
        sa.Column("dead_lettered_at", sa.TIMESTAMP(timezone=True), nullable=True),
        # --- scheduler dedup: APScheduler is not exactly-once --------------
        sa.Column("schedule_name", sa.Text, nullable=True),
        sa.Column("market_date", sa.Date, nullable=True),
        sa.Column("config_version", sa.Text, nullable=True),
        sa.Column(
            "created_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column("started_at", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("finished_at", sa.TIMESTAMP(timezone=True), nullable=True),
    )
    op.create_index(
        "uq_job_scheduled_once",
        "job",
        ["instrument_id", "market_date", "schedule_name", "config_version"],
        unique=True,
        postgresql_where=sa.text("schedule_name IS NOT NULL"),
    )
    # Claim query: WHERE status='QUEUED' AND next_attempt_at <= now()
    #              ORDER BY priority, next_attempt_at FOR UPDATE SKIP LOCKED
    op.create_index(
        "ix_job_claim",
        "job",
        ["priority", "next_attempt_at"],
        postgresql_where=sa.text("status = 'QUEUED'"),
    )
    # Reaper query: RUNNING jobs whose lease has expired.
    op.create_index(
        "ix_job_lease_expiry",
        "job",
        ["lease_expires_at"],
        postgresql_where=sa.text("status = 'RUNNING'"),
    )

    # ------------------------------------------------------------ review ----
    op.create_table(
        "review",
        sa.Column(
            "id",
            postgresql.UUID(as_uuid=True),
            primary_key=True,
            server_default=sa.text("gen_random_uuid()"),
        ),
        sa.Column(
            "run_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("analysis_run.run_id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column(
            "finding_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("finding.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("verdict", REVIEW_VERDICT, nullable=False),
        sa.Column("error_class", sa.Text, nullable=True),
        sa.Column("note", sa.Text, nullable=True),
        sa.Column(
            "is_golden",
            sa.Boolean,
            nullable=False,
            server_default=sa.text("false"),
            comment="Promoted into tests/golden/ as a regression case.",
        ),
        sa.Column("golden_path", sa.Text, nullable=True),
        sa.Column("reviewer", sa.Text, nullable=False),
        sa.Column(
            "reviewed_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint(
            "run_id IS NOT NULL OR finding_id IS NOT NULL",
            name="ck_review_targets_something",
        ),
    )
    op.create_index("ix_review_golden", "review", ["is_golden"])


def downgrade() -> None:
    for table in (
        "review",
        "job",
        "finding",
        "analysis_run",
        "source_document_raw",
        "source_document",
        "instrument",
    ):
        op.drop_table(table)

    bind = op.get_bind()
    for enum in reversed(ENUMS):
        enum.drop(bind, checkfirst=True)

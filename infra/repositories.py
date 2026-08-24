"""infra/repositories.py — typed access patterns over the V2 schema.

One repository per aggregate, each bound to a caller-owned ``Session``:
methods flush so defaults and constraints materialise, but never commit —
the unit of work belongs to the pipeline step or API handler. All statements
are parameterised SQLAlchemy constructs; no string SQL is ever built from
input. Inputs cross this boundary as validated core/ models, so the database
constraints are the last line of defence, not the first.

Licensing is enforced at the persist edge (AGENTS.md): raw text is stored
only when the document's licence allows full text, and a retention period
becomes a concrete ``purge_after`` timestamp at write time.

Queue claim/lease/reap logic is deliberately absent — it arrives with
``infra/queue.py`` in Week 6; this module only stores and reads rows.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from core import models as domain
from infra import models as orm

_HISTORY_MAX_LIMIT = 100


class _Repository:
    def __init__(self, session: Session) -> None:
        self._session = session


# =========================================================== instrument ===


class InstrumentRepository(_Repository):
    """instrument — exact resolution and idempotent seeding."""

    def get(self, instrument_id: uuid.UUID) -> orm.Instrument | None:
        return self._session.get(orm.Instrument, instrument_id)

    def resolve_active(self, ticker: str, mic: str) -> orm.Instrument | None:
        """Exact resolution (rubric H1): ticker + MIC, active row only."""
        stmt = sa.select(orm.Instrument).where(
            orm.Instrument.ticker == ticker,
            orm.Instrument.mic == mic,
            orm.Instrument.active_to.is_(None),
        )
        return self._session.scalars(stmt).one_or_none()

    def list_active(self) -> list[orm.Instrument]:
        stmt = (
            sa.select(orm.Instrument)
            .where(orm.Instrument.active_to.is_(None))
            .order_by(orm.Instrument.mic, orm.Instrument.ticker)
        )
        return list(self._session.scalars(stmt))

    def upsert(self, instrument: domain.Instrument) -> tuple[orm.Instrument, bool]:
        """Insert or update the active row for (mic, ticker); returns
        ``(row, created)``.

        The seed path: business attributes follow ``domain/universe.yaml``,
        while the UUID and ``created_at`` never change once assigned —
        tickers are mutable attributes, never identity (D-004). Fields the
        universe tracks beyond the table (fiscal calendar, filer category,
        sector) stay policy-file-only by design.
        """
        row = self.resolve_active(instrument.ticker, instrument.mic)
        created = row is None
        if row is None:
            row = orm.Instrument(
                ticker=instrument.ticker,
                mic=instrument.mic,
                active_from=instrument.active_from,
            )
            self._session.add(row)
        row.exchange = instrument.exchange
        row.company_name = instrument.company_name
        row.cik = instrument.cik
        row.currency = instrument.currency
        row.timezone = instrument.timezone
        row.fiscal_year_end_month = instrument.fiscal_year_end_month
        row.active_to = instrument.active_to
        self._session.flush()
        return row, created


# ====================================================== source document ===


class SourceDocumentRepository(_Repository):
    """source_document(+_raw) — immutable snapshots, licence-aware."""

    def persist(
        self,
        document: domain.SourceDocument,
        *,
        instrument_id: uuid.UUID,
        dedup_group_id: uuid.UUID | None = None,
    ) -> tuple[orm.SourceDocument, bool]:
        """Store one snapshot; returns ``(row, created)``.

        Idempotent on (content_hash, document_version): the same snapshot
        persisted twice returns the existing row untouched — snapshots are
        immutable, a changed document must arrive as a new version. Raw text
        is written only when the licence allows full text; ``retention_days``
        becomes ``purge_after = retrieved_at + N days``. ``dedup_group_id``
        is the resolved UUID of the group's original document, because the
        pack-local string ids do not exist at this layer.
        """
        existing = self._session.scalars(
            sa.select(orm.SourceDocument).where(
                orm.SourceDocument.content_hash == document.content_hash,
                orm.SourceDocument.document_version == document.document_version,
            )
        ).one_or_none()
        if existing is not None:
            return existing, False

        row = orm.SourceDocument(
            instrument_id=instrument_id,
            source_type=document.source_type,
            canonical_url=document.canonical_url,
            publisher=document.publisher,
            language=document.language,
            title=document.title,
            summary=document.summary,
            published_at=document.published_at,
            first_seen_at=document.first_seen_at,
            retrieved_at=document.retrieved_at,
            data_period=document.data_period,
            document_version=document.document_version,
            content_hash=document.content_hash,
            accession_no=document.accession_no,
            license_policy=document.license_policy,
            full_text_allowed=document.full_text_allowed,
            retention_days=document.retention_days,
            dedup_class=document.dedup_class,
            dedup_group_id=dedup_group_id,
            fetch_status=document.fetch_status,
            provider=document.provider,
        )
        self._session.add(row)
        self._session.flush()

        if document.canonical_text is not None and document.full_text_allowed:
            purge_after = (
                document.retrieved_at + timedelta(days=document.retention_days)
                if document.retention_days is not None
                else None
            )
            self._session.add(
                orm.SourceDocumentRaw(
                    document_id=row.id,
                    raw_text=document.canonical_text,
                    char_len=len(document.canonical_text),
                    storage_policy=document.license_policy,
                    purge_after=purge_after,
                )
            )
            self._session.flush()
        return row, True

    def get(self, document_id: uuid.UUID) -> orm.SourceDocument | None:
        return self._session.get(orm.SourceDocument, document_id)

    def get_raw(self, document_id: uuid.UUID) -> orm.SourceDocumentRaw | None:
        return self._session.get(orm.SourceDocumentRaw, document_id)


# ======================================================== analysis run ====


class AnalysisRunRepository(_Repository):
    """analysis_run — completed outcomes, idempotent on the fingerprint."""

    def record(
        self,
        *,
        run_id: uuid.UUID,
        instrument_id: uuid.UUID,
        as_of: datetime,
        market_date: date,
        outcome: domain.AnalysisOutcome,
        manifest: Mapping[str, Any],
        request_fingerprint: str,
        reasoning: str | None = None,
        evidence_quality: Mapping[str, Any] | None = None,
        n_findings_accepted: int = 0,
        n_findings_rejected: int = 0,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_usd: Decimal | None = None,
        latency_ms: int | None = None,
        trigger: str = "user",
        client_idempotency_key: str | None = None,
        completed_at: datetime | None = None,
    ) -> tuple[orm.AnalysisRun, bool]:
        """Persist one completed run; returns ``(row, created)``.

        Idempotent on ``request_fingerprint`` (uq_run_fingerprint): a replayed
        request returns the already-stored run instead of inserting twice.
        ``outcome`` is a validated ``AnalysisOutcome``, so the stance/status/
        reason-code contract is impossible to violate from this path; the
        CHECK constraints still back it at the database level.
        """
        stmt = (
            pg_insert(orm.AnalysisRun)
            .values(
                run_id=run_id,
                instrument_id=instrument_id,
                as_of=as_of,
                market_date=market_date,
                analysis_status=outcome.analysis_status,
                stance=outcome.stance,
                reason_code=(
                    outcome.reason_code.value if outcome.reason_code else None
                ),
                override_reason=(
                    outcome.override_reason.value if outcome.override_reason else None
                ),
                reasoning=reasoning,
                evidence_quality=(
                    dict(evidence_quality) if evidence_quality is not None else None
                ),
                manifest=dict(manifest),
                n_findings_accepted=n_findings_accepted,
                n_findings_rejected=n_findings_rejected,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
                client_idempotency_key=client_idempotency_key,
                request_fingerprint=request_fingerprint,
                trigger=trigger,
                completed_at=completed_at,
            )
            .on_conflict_do_nothing(constraint="uq_run_fingerprint")
            .returning(orm.AnalysisRun)
        )
        row = self._session.scalars(stmt).one_or_none()
        if row is not None:
            return row, True
        existing = self._session.scalars(
            sa.select(orm.AnalysisRun).where(
                orm.AnalysisRun.request_fingerprint == request_fingerprint
            )
        ).one()
        return existing, False

    def get(self, run_id: uuid.UUID) -> orm.AnalysisRun | None:
        return self._session.get(orm.AnalysisRun, run_id)

    def history(
        self,
        instrument_id: uuid.UUID,
        *,
        limit: int = 20,
        before: tuple[datetime, uuid.UUID] | None = None,
    ) -> list[orm.AnalysisRun]:
        """Run history, newest first, with deterministic keyset pagination.

        Ordering is ``(as_of, run_id)`` descending so ties on ``as_of`` cannot
        reshuffle between pages; pass the last row's pair as ``before`` to
        fetch the next page.
        """
        if not 1 <= limit <= _HISTORY_MAX_LIMIT:
            raise ValueError(f"limit must be within 1..{_HISTORY_MAX_LIMIT}")
        stmt = sa.select(orm.AnalysisRun).where(
            orm.AnalysisRun.instrument_id == instrument_id
        )
        if before is not None:
            before_as_of, before_run_id = before
            stmt = stmt.where(
                sa.tuple_(orm.AnalysisRun.as_of, orm.AnalysisRun.run_id)
                < sa.tuple_(sa.literal(before_as_of), sa.literal(before_run_id))
            )
        stmt = stmt.order_by(
            orm.AnalysisRun.as_of.desc(), orm.AnalysisRun.run_id.desc()
        ).limit(limit)
        return list(self._session.scalars(stmt))


# ============================================================= finding ====


class FindingRepository(_Repository):
    """finding — persistence of verified and rejected findings per run."""

    def add_accepted(
        self,
        run_id: uuid.UUID,
        findings: Sequence[domain.VerifiedFinding],
        *,
        document_ids: Mapping[str, uuid.UUID],
        start_ordinal: int = 1,
    ) -> list[orm.Finding]:
        """Persist accepted findings in citation order.

        ``document_ids`` maps pack-local document ids to source_document
        UUIDs; a finding whose id is absent persists with a NULL document —
        valid only for market-data findings (see migration 0001).
        """
        rows = [
            orm.Finding(
                run_id=run_id,
                document_id=document_ids.get(finding.document_id),
                label=finding.label,
                ordinal=start_ordinal + offset,
                metric=finding.fact.metric,
                value=_decimal(finding.fact.value, digits=6),
                unit=finding.fact.unit.value if finding.fact.unit else None,
                period=finding.fact.period,
                comparison=(
                    finding.fact.comparison.value if finding.fact.comparison else None
                ),
                direction=finding.interpretation.direction,
                materiality=finding.interpretation.materiality,
                category=finding.interpretation.category.value,
                statement=finding.statement,
                source_text=finding.source_text,
                span_start=finding.span_start,
                span_end=finding.span_end,
                match_method=finding.match_method,
                match_score=_decimal(finding.match_score, digits=2),
                verification_status=finding.verification_status,
                weight=_decimal(finding.weight, digits=4),
            )
            for offset, finding in enumerate(findings)
        ]
        self._session.add_all(rows)
        self._session.flush()
        return rows

    def add_rejected(
        self,
        run_id: uuid.UUID,
        rejections: Sequence[tuple[domain.RawFinding, domain.RejectedFinding]],
        *,
        document_ids: Mapping[str, uuid.UUID],
        start_ordinal: int = 1,
    ) -> list[orm.Finding]:
        """Persist rejected findings for diagnostics and KPI accounting.

        Each pair carries the raw Pass A finding (interpretation and claimed
        quote) and the verifier's rejection; the quote is stored for
        diagnostics only and is never shown to a user.
        """
        rows: list[orm.Finding] = []
        for offset, (raw, rejected) in enumerate(rejections):
            if raw.label != rejected.label:
                raise ValueError(
                    f"raw finding {raw.label!r} does not match "
                    f"rejection {rejected.label!r}"
                )
            rows.append(
                orm.Finding(
                    run_id=run_id,
                    document_id=document_ids.get(raw.document_id),
                    label=raw.label,
                    ordinal=start_ordinal + offset,
                    metric=raw.fact.metric,
                    value=_decimal(raw.fact.value, digits=6),
                    unit=raw.fact.unit.value if raw.fact.unit else None,
                    period=raw.fact.period,
                    comparison=(
                        raw.fact.comparison.value if raw.fact.comparison else None
                    ),
                    direction=raw.interpretation.direction,
                    materiality=raw.interpretation.materiality,
                    category=raw.interpretation.category.value,
                    statement=raw.statement,
                    claimed_quote=raw.claimed_quote,
                    verification_status=domain.VerificationStatus.REJECTED,
                    reject_reason=rejected.reject_reason.value,
                    verification_detail=dict(rejected.detail) or None,
                )
            )
        self._session.add_all(rows)
        self._session.flush()
        return rows

    def list_for_run(self, run_id: uuid.UUID) -> list[orm.Finding]:
        stmt = (
            sa.select(orm.Finding)
            .where(orm.Finding.run_id == run_id)
            .order_by(orm.Finding.ordinal)
        )
        return list(self._session.scalars(stmt))


# ================================================================= job ====


class JobRepository(_Repository):
    """job — enqueue and lookup; claiming and leasing arrive with Week 6."""

    def enqueue(
        self,
        *,
        instrument_id: uuid.UUID,
        payload: Mapping[str, Any],
        kind: str = "analysis",
        run_id: uuid.UUID | None = None,
        priority: int = 5,
        schedule_name: str | None = None,
        market_date: date | None = None,
        config_version: str | None = None,
    ) -> tuple[orm.Job, bool]:
        """Queue one job; returns ``(row, created)``.

        A scheduled job (``schedule_name`` set) is deduplicated on
        (instrument, market date, schedule, config version) via the partial
        unique index, so a deploy or scheduler restart cannot double-fire —
        the existing row comes back instead. User-triggered jobs always
        insert; their dedup happens on the run fingerprint.
        """
        if schedule_name is not None and (
            market_date is None or config_version is None
        ):
            raise ValueError("a scheduled job needs market_date and config_version")

        values: dict[str, Any] = {
            "kind": kind,
            "run_id": run_id,
            "instrument_id": instrument_id,
            "payload": dict(payload),
            "priority": priority,
            "schedule_name": schedule_name,
            "market_date": market_date,
            "config_version": config_version,
        }
        if schedule_name is None:
            row = orm.Job(**values)
            self._session.add(row)
            self._session.flush()
            return row, True

        stmt = (
            pg_insert(orm.Job)
            .values(**values)
            .on_conflict_do_nothing(
                index_elements=[
                    "instrument_id",
                    "market_date",
                    "schedule_name",
                    "config_version",
                ],
                index_where=sa.text("schedule_name IS NOT NULL"),
            )
            .returning(orm.Job)
        )
        inserted = self._session.scalars(stmt).one_or_none()
        if inserted is not None:
            return inserted, True
        existing = self._session.scalars(
            sa.select(orm.Job).where(
                orm.Job.instrument_id == instrument_id,
                orm.Job.market_date == market_date,
                orm.Job.schedule_name == schedule_name,
                orm.Job.config_version == config_version,
            )
        ).one()
        return existing, False

    def get(self, job_id: uuid.UUID) -> orm.Job | None:
        return self._session.get(orm.Job, job_id)


# ========================================================== checkpoint ====


class CheckpointRepository(_Repository):
    """analysis_checkpoint — append-only; no update or delete by design."""

    def append(
        self,
        *,
        run_id: uuid.UUID,
        step_name: str,
        state_version: int,
        attempt: int,
        state: Mapping[str, Any],
        state_hash: str,
    ) -> orm.AnalysisCheckpoint:
        """Append one step checkpoint.

        ``state`` must reference documents by id, never embed raw text (see
        migration 0002); ``state_hash`` is the sha256 a resume verifies
        before trusting the payload. Re-running the same (run, step, attempt)
        violates uq_checkpoint_step_attempt — a retry must bump ``attempt``.
        """
        if re.fullmatch(domain.SHA256_RE, state_hash) is None:
            raise ValueError("state_hash must be a sha256 hex digest")
        row = orm.AnalysisCheckpoint(
            run_id=run_id,
            step_name=step_name,
            state_version=state_version,
            attempt=attempt,
            state=dict(state),
            state_hash=state_hash,
        )
        self._session.add(row)
        self._session.flush()
        return row

    def latest(self, run_id: uuid.UUID) -> orm.AnalysisCheckpoint | None:
        """The most recent checkpoint of a run — the resume entry point.

        Ordered by ``seq``, the identity column: ``created_at`` is ``now()``
        and therefore identical for every checkpoint of one transaction.
        """
        stmt = (
            sa.select(orm.AnalysisCheckpoint)
            .where(orm.AnalysisCheckpoint.run_id == run_id)
            .order_by(orm.AnalysisCheckpoint.seq.desc())
            .limit(1)
        )
        return self._session.scalars(stmt).one_or_none()


# =============================================================== usage ====


class UsageRepository(_Repository):
    """usage_bucket — atomic daily quota/budget counters (D-008)."""

    def add_usage(
        self,
        *,
        bucket_key: str,
        bucket_date: date,
        requests: int = 1,
        cost_usd: Decimal = Decimal("0"),
    ) -> orm.UsageBucket:
        """Atomically add to one subject's daily counters.

        UPSERT (``ON CONFLICT DO UPDATE`` against the primary key) keeps the
        counters correct with any number of app instances — read-modify-write
        would lose increments under concurrency.
        """
        if requests < 0 or cost_usd < 0:
            raise ValueError("usage increments cannot be negative")
        stmt = (
            pg_insert(orm.UsageBucket)
            .values(
                bucket_key=bucket_key,
                bucket_date=bucket_date,
                request_count=requests,
                cost_usd=cost_usd,
            )
            .on_conflict_do_update(
                constraint="pk_usage_bucket",
                set_={
                    "request_count": orm.UsageBucket.request_count + requests,
                    "cost_usd": orm.UsageBucket.cost_usd + cost_usd,
                    "updated_at": sa.func.now(),
                },
            )
            .returning(orm.UsageBucket)
        )
        return self._session.scalars(stmt).one()

    def get(self, bucket_key: str, bucket_date: date) -> orm.UsageBucket | None:
        return self._session.get(orm.UsageBucket, (bucket_key, bucket_date))


# ============================================================== review ====


class ReviewRepository(_Repository):
    """review — human/golden verdicts bound to a run or a finding."""

    def add(
        self,
        *,
        verdict: orm.ReviewVerdict,
        reviewer: str,
        run_id: uuid.UUID | None = None,
        finding_id: uuid.UUID | None = None,
        error_class: str | None = None,
        note: str | None = None,
        is_golden: bool = False,
        golden_path: str | None = None,
    ) -> orm.Review:
        if run_id is None and finding_id is None:
            raise ValueError("a review must target a run or a finding")
        row = orm.Review(
            verdict=verdict,
            reviewer=reviewer,
            run_id=run_id,
            finding_id=finding_id,
            error_class=error_class,
            note=note,
            is_golden=is_golden,
            golden_path=golden_path,
        )
        self._session.add(row)
        self._session.flush()
        return row

    def list_golden(self) -> list[orm.Review]:
        stmt = (
            sa.select(orm.Review)
            .where(orm.Review.is_golden.is_(True))
            .order_by(orm.Review.reviewed_at)
        )
        return list(self._session.scalars(stmt))


# ============================================================= helpers ====


def _decimal(value: float | None, *, digits: int) -> Decimal | None:
    """Convert a float to a Decimal rounded to the column scale.

    ``Decimal(str(round(...)))`` avoids binary-float artefacts like
    0.30000000000000004 leaking into NUMERIC columns.
    """
    if value is None:
        return None
    return Decimal(str(round(value, digits)))

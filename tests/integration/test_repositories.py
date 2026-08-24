"""Repository behaviour on real PostgreSQL (Week 2 deliverables).

Exit-gate coverage: idempotent seeding of the 10-instrument universe,
immutable evidence persistence with licence enforcement at the write edge,
fingerprint-idempotent run recording, deterministic history pagination,
finding round-trips, append-only checkpoints, atomic usage counters and
schedule-deduplicated job enqueueing.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from core import models as domain
from core.policies import load_universe
from infra import models as orm
from infra.repositories import (
    AnalysisRunRepository,
    CheckpointRepository,
    FindingRepository,
    InstrumentRepository,
    JobRepository,
    ReviewRepository,
    SourceDocumentRepository,
    UsageRepository,
)
from scripts.seed_instruments import seed

BASE = datetime(2026, 8, 24, 13, 0, tzinfo=UTC)
STATE_HASH = "a" * 64


def make_document(
    text: str,
    *,
    allowed: bool = True,
    retention: int | None = 30,
    doc_id: str = "doc-1",
    label: str = "N1",
) -> domain.SourceDocument:
    return domain.SourceDocument(
        document_id=doc_id,
        label=label,
        source_type=domain.SourceType.LICENSED_NEWS,
        provider="synthetic_fixture",
        first_seen_at=BASE,
        retrieved_at=BASE,
        content_hash=domain.content_hash(text),
        license_policy="synthetic_fixture",
        full_text_allowed=allowed,
        retention_days=retention,
        canonical_text=text,
    )


def record_run(
    session: Session,
    instrument_id: uuid.UUID,
    *,
    fingerprint: str = "fp-1",
    as_of: datetime = BASE,
    run_id: uuid.UUID | None = None,
) -> tuple[orm.AnalysisRun, bool]:
    return AnalysisRunRepository(session).record(
        run_id=run_id or uuid.uuid4(),
        instrument_id=instrument_id,
        as_of=as_of,
        market_date=as_of.date(),
        outcome=domain.AnalysisOutcome(
            analysis_status=domain.AnalysisStatus.SUCCEEDED,
            stance=domain.Stance.BULLISH,
        ),
        manifest={"rubric_version": "rubric@v1"},
        request_fingerprint=fingerprint,
    )


# ---------------------------------------------------------- instruments --


def test_seed_is_idempotent_for_the_whole_universe(db_session: Session) -> None:
    universe = load_universe()
    assert seed(db_session, universe) == (10, 0)
    first_ids = {
        (row.mic, row.ticker): row.id
        for row in InstrumentRepository(db_session).list_active()
    }
    assert seed(db_session, universe) == (0, 10)
    rows = InstrumentRepository(db_session).list_active()
    assert len(rows) == 10
    assert {(row.mic, row.ticker): row.id for row in rows} == first_ids


def test_resolve_active_is_exact_on_ticker_and_mic(db_session: Session) -> None:
    seed(db_session, load_universe())
    repository = InstrumentRepository(db_session)
    row = repository.resolve_active("AAPL", "XNAS")
    assert row is not None and row.cik == "0000320193"
    assert repository.resolve_active("AAPL", "XNYS") is None


def test_upsert_updates_attributes_but_never_identity(db_session: Session) -> None:
    universe = load_universe()
    repository = InstrumentRepository(db_session)
    original, created = repository.upsert(universe.instruments[0])
    assert created
    renamed = universe.instruments[0].model_copy(
        update={"company_name": "Renamed Inc."}
    )
    updated, created = repository.upsert(renamed)
    assert not created
    assert updated.id == original.id
    assert updated.company_name == "Renamed Inc."
    fetched = repository.get(original.id)
    assert fetched is not None and fetched.company_name == "Renamed Inc."


# ----------------------------------------------------- source documents --


def test_persist_stores_raw_text_with_purge_deadline(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    repository = SourceDocumentRepository(db_session)
    document = make_document("Revenue grew 12% year over year.")
    row, created = repository.persist(document, instrument_id=instrument_id)
    assert created
    raw = repository.get_raw(row.id)
    assert raw is not None
    assert raw.raw_text == document.canonical_text
    assert raw.char_len == len(document.canonical_text or "")
    assert raw.purge_after == BASE + timedelta(days=30)


def test_persist_is_idempotent_on_hash_and_version(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    repository = SourceDocumentRepository(db_session)
    document = make_document("Same snapshot text.")
    first, created_first = repository.persist(document, instrument_id=instrument_id)
    again, created_again = repository.persist(document, instrument_id=instrument_id)
    assert created_first and not created_again
    assert again.id == first.id
    assert repository.get(first.id) is not None


def test_persist_withholds_raw_text_when_licence_forbids(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    repository = SourceDocumentRepository(db_session)
    document = make_document(
        "Headline only, full text not licensed.", allowed=False, retention=None
    )
    row, _ = repository.persist(document, instrument_id=instrument_id)
    assert repository.get_raw(row.id) is None


# ------------------------------------------------------- analysis runs --


def test_record_is_idempotent_on_fingerprint(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    first, created = record_run(db_session, instrument_id, fingerprint="fp-same")
    assert created
    replay, created_again = record_run(db_session, instrument_id, fingerprint="fp-same")
    assert not created_again
    assert replay.run_id == first.run_id
    assert AnalysisRunRepository(db_session).get(first.run_id) is not None


def test_history_orders_and_paginates_deterministically(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    repository = AnalysisRunRepository(db_session)
    runs = [
        record_run(
            db_session,
            instrument_id,
            fingerprint=f"fp-{offset}",
            as_of=BASE + timedelta(hours=offset),
        )[0]
        for offset in range(3)
    ]
    first_page = repository.history(instrument_id, limit=2)
    assert [row.run_id for row in first_page] == [runs[2].run_id, runs[1].run_id]
    last = first_page[-1]
    second_page = repository.history(
        instrument_id, limit=2, before=(last.as_of, last.run_id)
    )
    assert [row.run_id for row in second_page] == [runs[0].run_id]
    with pytest.raises(ValueError, match="limit"):
        repository.history(instrument_id, limit=0)


# ------------------------------------------------------------ findings --


def test_findings_round_trip_accepted_and_rejected(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    run, _ = record_run(db_session, instrument_id)
    document_row, _ = SourceDocumentRepository(db_session).persist(
        make_document("Revenue grew 12% year over year."),
        instrument_id=instrument_id,
    )
    document_ids = {"doc-1": document_row.id}

    accepted = FindingRepository(db_session).add_accepted(
        run.run_id,
        [
            domain.VerifiedFinding(
                label="N1",
                document_id="doc-1",
                statement="Revenue grew 12% year over year",
                fact=domain.Fact(
                    metric="revenue_growth",
                    value=12.0,
                    unit=domain.Unit.PERCENT,
                    period="FY2026-Q2",
                    comparison=domain.Comparison.YEAR_OVER_YEAR,
                ),
                interpretation=domain.Interpretation(
                    direction=domain.Direction.POSITIVE,
                    materiality=domain.Materiality.HIGH,
                    category=domain.FindingCategory.EARNINGS,
                ),
                source_text="Revenue grew 12%",
                span_start=0,
                span_end=16,
                match_method=domain.MatchMethod.EXACT,
                match_score=100.0,
                verification_status=domain.VerificationStatus.NUMERIC_VERIFIED,
                weight=0.95,
            )
        ],
        document_ids=document_ids,
    )
    raw = domain.RawFinding(
        label="N2",
        document_id="doc-1",
        statement="Margins doubled",
        claimed_quote="margins doubled overnight",
        interpretation=domain.Interpretation(
            direction=domain.Direction.POSITIVE,
            materiality=domain.Materiality.MEDIUM,
            category=domain.FindingCategory.EARNINGS,
        ),
    )
    rejected = domain.RejectedFinding(
        label="N2",
        document_id="doc-1",
        statement="Margins doubled",
        reject_reason=domain.RejectReason.SPAN_NOT_GROUNDED,
        detail={"best_score": 41},
    )
    FindingRepository(db_session).add_rejected(
        run.run_id, [(raw, rejected)], document_ids=document_ids, start_ordinal=2
    )

    rows = FindingRepository(db_session).list_for_run(run.run_id)
    assert [row.label for row in rows] == ["N1", "N2"]
    assert rows[0].weight == Decimal("0.95")
    assert rows[0].claimed_quote is None
    assert rows[1].claimed_quote == "margins doubled overnight"
    assert rows[1].reject_reason == "SPAN_NOT_GROUNDED"
    assert accepted[0].document_id == document_row.id


def test_rejected_pair_labels_must_match(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    run, _ = record_run(db_session, instrument_id)
    raw = domain.RawFinding(
        label="N1",
        document_id="doc-1",
        statement="s",
        claimed_quote="q",
        interpretation=domain.Interpretation(
            direction=domain.Direction.NEUTRAL,
            materiality=domain.Materiality.LOW,
            category=domain.FindingCategory.OTHER,
        ),
    )
    rejected = domain.RejectedFinding(
        label="N9",
        document_id="doc-1",
        statement="s",
        reject_reason=domain.RejectReason.EMPTY_QUOTE,
    )
    with pytest.raises(ValueError, match="does not match"):
        FindingRepository(db_session).add_rejected(
            run.run_id, [(raw, rejected)], document_ids={}
        )


# ---------------------------------------------------------- checkpoints --


def test_checkpoint_appends_and_returns_latest(db_session: Session) -> None:
    repository = CheckpointRepository(db_session)
    run_id = uuid.uuid4()  # no analysis_run row yet — by design (D-007)
    repository.append(
        run_id=run_id,
        step_name="evidence_pack",
        state_version=1,
        attempt=0,
        state={"documents": ["doc-1"]},
        state_hash=STATE_HASH,
    )
    latest = repository.append(
        run_id=run_id,
        step_name="pass_a",
        state_version=1,
        attempt=0,
        state={"findings": 3},
        state_hash=STATE_HASH,
    )
    found = repository.latest(run_id)
    assert found is not None and found.id == latest.id
    assert repository.latest(uuid.uuid4()) is None


def test_checkpoint_retry_must_bump_attempt(db_session: Session) -> None:
    repository = CheckpointRepository(db_session)
    run_id = uuid.uuid4()
    repository.append(
        run_id=run_id,
        step_name="pass_a",
        state_version=1,
        attempt=0,
        state={},
        state_hash=STATE_HASH,
    )
    db_session.commit()
    with pytest.raises(IntegrityError, match="uq_checkpoint_step_attempt"):
        repository.append(
            run_id=run_id,
            step_name="pass_a",
            state_version=1,
            attempt=0,
            state={},
            state_hash=STATE_HASH,
        )


def test_checkpoint_rejects_malformed_state_hash(db_session: Session) -> None:
    with pytest.raises(ValueError, match="sha256"):
        CheckpointRepository(db_session).append(
            run_id=uuid.uuid4(),
            step_name="pass_a",
            state_version=1,
            attempt=0,
            state={},
            state_hash="not-a-hash",
        )


# --------------------------------------------------------------- usage --


def test_usage_counters_accumulate_atomically(db_session: Session) -> None:
    repository = UsageRepository(db_session)
    repository.add_usage(
        bucket_key="session:abc",
        bucket_date=BASE.date(),
        cost_usd=Decimal("0.010000"),
    )
    row = repository.add_usage(
        bucket_key="session:abc",
        bucket_date=BASE.date(),
        requests=2,
        cost_usd=Decimal("0.005000"),
    )
    assert row.request_count == 3
    assert row.cost_usd == Decimal("0.015000")
    assert repository.get("session:abc", BASE.date()) is not None
    assert repository.get("session:other", BASE.date()) is None
    with pytest.raises(ValueError, match="negative"):
        repository.add_usage(
            bucket_key="session:abc", bucket_date=BASE.date(), requests=-1
        )


# ----------------------------------------------------------------- jobs --


def test_scheduled_enqueue_deduplicates(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    repository = JobRepository(db_session)
    first, created = repository.enqueue(
        instrument_id=instrument_id,
        payload={"symbol": "TST"},
        schedule_name="daily",
        market_date=BASE.date(),
        config_version="config@v1",
    )
    assert created
    again, created_again = repository.enqueue(
        instrument_id=instrument_id,
        payload={"symbol": "TST"},
        schedule_name="daily",
        market_date=BASE.date(),
        config_version="config@v1",
    )
    assert not created_again
    assert again.id == first.id
    assert repository.get(first.id) is not None


def test_user_triggered_jobs_always_insert(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    repository = JobRepository(db_session)
    first, _ = repository.enqueue(instrument_id=instrument_id, payload={})
    second, _ = repository.enqueue(instrument_id=instrument_id, payload={})
    assert first.id != second.id
    assert first.status is orm.JobStatus.QUEUED


def test_scheduled_enqueue_requires_full_dedup_key(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    with pytest.raises(ValueError, match="scheduled job"):
        JobRepository(db_session).enqueue(
            instrument_id=instrument_id, payload={}, schedule_name="daily"
        )


# --------------------------------------------------------------- review --


def test_review_binds_to_run_and_lists_golden(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    run, _ = record_run(db_session, instrument_id)
    repository = ReviewRepository(db_session)
    repository.add(verdict=orm.ReviewVerdict.GOOD, reviewer="owner", run_id=run.run_id)
    golden = repository.add(
        verdict=orm.ReviewVerdict.MISSED_INFO,
        reviewer="owner",
        run_id=run.run_id,
        is_golden=True,
        golden_path="tests/golden/balanced/TST_2026-08-24",
    )
    assert [row.id for row in repository.list_golden()] == [golden.id]
    with pytest.raises(ValueError, match="target"):
        repository.add(verdict=orm.ReviewVerdict.GOOD, reviewer="owner")

"""Database-level contract enforcement (§7.3; DB-004..DB-009, DB-012).

Every insert here goes through raw parameterised SQL on purpose: the point
is that PostgreSQL itself rejects impossible states even if application
validation is bypassed entirely. The Pydantic layer is tested in tests/unit.
"""

from __future__ import annotations

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import DataError, IntegrityError
from sqlalchemy.orm import Session

RUN_INSERT = sa.text(
    """
    INSERT INTO analysis_run
        (run_id, instrument_id, as_of, market_date, analysis_status, stance,
         reason_code, request_fingerprint, manifest)
    VALUES
        (:run_id, :instrument_id, now(), current_date, :status, :stance,
         :reason_code, :fingerprint, '{}')
    """
)

FINDING_INSERT = sa.text(
    """
    INSERT INTO finding
        (run_id, label, ordinal, direction, materiality, category, statement,
         verification_status, reject_reason, value, unit, period)
    VALUES
        (:run_id, :label, :ordinal, 'POSITIVE', 'HIGH', 'earnings', 'stmt',
         :verification_status, :reject_reason, :value, :unit, :period)
    """
)


def _insert_run(
    db_session: Session, instrument_id: uuid.UUID, **overrides: Any
) -> uuid.UUID:
    run_id = uuid.uuid4()
    parameters: dict[str, Any] = {
        "run_id": run_id,
        "instrument_id": instrument_id,
        "status": "SUCCEEDED",
        "stance": "BULLISH",
        "reason_code": None,
        "fingerprint": f"fp-{run_id}",
    }
    parameters.update(overrides)
    db_session.execute(RUN_INSERT, parameters)
    return run_id


# ------------------------------------------------ stance/status contract --


def test_failed_run_cannot_carry_stance(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    with pytest.raises(IntegrityError, match="ck_stance_only_when_succeeded"):
        _insert_run(
            db_session,
            instrument_id,
            status="FAILED",
            stance="BULLISH",
            reason_code="PIPELINE_ERROR",
        )


def test_insufficient_run_cannot_carry_stance(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    with pytest.raises(IntegrityError, match="ck_stance_only_when_succeeded"):
        _insert_run(
            db_session,
            instrument_id,
            status="INSUFFICIENT",
            stance="BEARISH",
            reason_code="NO_ACCEPTED_FINDINGS",
        )


def test_succeeded_run_requires_stance(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    with pytest.raises(IntegrityError, match="ck_stance_only_when_succeeded"):
        _insert_run(db_session, instrument_id, stance=None)


def test_non_success_requires_reason_code(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    with pytest.raises(IntegrityError, match="ck_reason_code_required_on_non_success"):
        _insert_run(db_session, instrument_id, status="FAILED", stance=None)


def test_succeeded_run_with_stance_is_accepted(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    run_id = _insert_run(db_session, instrument_id)
    stored = db_session.execute(
        sa.text("SELECT stance FROM analysis_run WHERE run_id = :run_id"),
        {"run_id": run_id},
    ).scalar_one()
    assert stored == "BULLISH"


def test_stance_enum_rejects_unknown_value(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    with pytest.raises(DataError):
        _insert_run(db_session, instrument_id, stance="HOLD")


def test_request_fingerprint_is_unique(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    _insert_run(db_session, instrument_id, fingerprint="fp-dup")
    db_session.commit()
    with pytest.raises(IntegrityError, match="uq_run_fingerprint"):
        _insert_run(db_session, instrument_id, fingerprint="fp-dup")


# ------------------------------------------------------ instrument rows --


def test_one_active_row_per_mic_and_ticker(db_session: Session) -> None:
    insert = sa.text(
        """
        INSERT INTO instrument
            (ticker, mic, exchange, company_name, currency, timezone,
             active_from, active_to)
        VALUES
            ('DUP', 'XNAS', 'Nasdaq', 'Dup Inc.', 'USD', 'America/New_York',
             '2026-01-01', :active_to)
        """
    )
    db_session.execute(insert, {"active_to": "2026-06-30"})  # retired row
    db_session.execute(insert, {"active_to": None})  # active row
    db_session.commit()
    with pytest.raises(IntegrityError, match="uq_instrument_active"):
        db_session.execute(insert, {"active_to": None})


# ------------------------------------------------------------- finding --


def _finding_parameters(run_id: uuid.UUID, **overrides: Any) -> dict[str, Any]:
    parameters: dict[str, Any] = {
        "run_id": run_id,
        "label": "F1",
        "ordinal": 1,
        "verification_status": "GROUNDED",
        "reject_reason": None,
        "value": None,
        "unit": None,
        "period": None,
    }
    parameters.update(overrides)
    return parameters


def test_rejected_finding_requires_reject_reason(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    run_id = _insert_run(db_session, instrument_id)
    with pytest.raises(IntegrityError, match="ck_reject_reason_required"):
        db_session.execute(
            FINDING_INSERT,
            _finding_parameters(run_id, verification_status="REJECTED"),
        )


def test_numeric_fact_must_be_fully_typed(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    run_id = _insert_run(db_session, instrument_id)
    with pytest.raises(IntegrityError, match="ck_numeric_fact_is_typed"):
        db_session.execute(FINDING_INSERT, _finding_parameters(run_id, value=12.5))


def test_finding_label_unique_per_run(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    run_id = _insert_run(db_session, instrument_id)
    db_session.execute(FINDING_INSERT, _finding_parameters(run_id))
    db_session.commit()
    with pytest.raises(IntegrityError, match="uq_finding_label_per_run"):
        db_session.execute(FINDING_INSERT, _finding_parameters(run_id, ordinal=2))


# -------------------------------------------------------- job schedule --


def test_scheduled_job_cannot_double_fire(
    db_session: Session, instrument_id: uuid.UUID
) -> None:
    insert = sa.text(
        """
        INSERT INTO job
            (instrument_id, payload, schedule_name, market_date, config_version)
        VALUES
            (:instrument_id, '{}', 'daily', '2026-08-24', 'config@v1')
        """
    )
    db_session.execute(insert, {"instrument_id": instrument_id})
    db_session.commit()
    with pytest.raises(IntegrityError, match="uq_job_scheduled_once"):
        db_session.execute(insert, {"instrument_id": instrument_id})


# --------------------------------------------------------------- review --


def test_review_must_target_run_or_finding(db_session: Session) -> None:
    with pytest.raises(IntegrityError, match="ck_review_targets_something"):
        db_session.execute(
            sa.text("INSERT INTO review (verdict, reviewer) VALUES ('GOOD', 'owner')")
        )


# ---------------------------------------------------------- usage bucket --


def test_usage_counters_cannot_go_negative(db_session: Session) -> None:
    with pytest.raises(IntegrityError, match="ck_usage_requests_non_negative"):
        db_session.execute(
            sa.text(
                """
                INSERT INTO usage_bucket (bucket_key, bucket_date, request_count)
                VALUES ('session:x', '2026-08-24', -1)
                """
            )
        )

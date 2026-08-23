"""Contract tests for core/models.py — the invariants the database also enforces."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from pydantic import ValidationError

from core.models import (
    REASON_CODE_STATUS,
    AnalysisOutcome,
    AnalysisStatus,
    Comparison,
    DedupClass,
    Direction,
    EvidencePack,
    Fact,
    FilerCategory,
    FinancialsSnapshot,
    FinancialsStatus,
    FindingCategory,
    FiscalCalendar,
    Instrument,
    InstrumentRef,
    Interpretation,
    MatchMethod,
    Materiality,
    NewsSnapshot,
    NewsStatus,
    OverrideReason,
    PriceSnapshot,
    PriceStatus,
    RawFinding,
    ReasonCode,
    RejectedFinding,
    RejectReason,
    SourceDocument,
    SourceType,
    Stance,
    Unit,
    VerificationStatus,
    VerifiedFinding,
    content_hash,
)

AS_OF = datetime(2026, 5, 20, 13, 0, tzinfo=UTC)
INTERP = Interpretation(
    direction=Direction.POSITIVE,
    materiality=Materiality.HIGH,
    category=FindingCategory.EARNINGS,
)


def _doc(
    text: str = "Revenue increased 12% in the quarter.\n", **overrides: object
) -> dict:
    base: dict = {
        "document_id": "doc-1",
        "label": "D1",
        "source_type": SourceType.LICENSED_NEWS,
        "provider": "synthetic_fixture",
        "first_seen_at": AS_OF - timedelta(days=1),
        "retrieved_at": AS_OF,
        "content_hash": content_hash(text),
        "license_policy": "synthetic_fixture",
        "full_text_allowed": True,
        "canonical_text": text,
    }
    base.update(overrides)
    return base


def _pack(**overrides: object) -> dict:
    base: dict = {
        "pack_version": 1,
        "instrument": {"ticker": "AAPL", "mic": "XNAS", "cik": "0000320193"},
        "as_of": AS_OF,
        "market_date": date(2026, 5, 20),
        "price": {
            "status": "OK",
            "provider": "synthetic_fixture",
            "session_date": date(2026, 5, 19),
            "raw_close": 100.0,
            "adj_close": 100.0,
        },
        "financials": {
            "status": "UNAVAILABLE",
            "provider": "synthetic_fixture",
            "expected_period": "FY2026-Q2",
        },
        "news": {
            "status": "EMPTY",
            "provider": "synthetic_fixture",
            "lookback_days": 7,
            "window_start": AS_OF - timedelta(days=7),
            "window_end": AS_OF,
            "article_count": 0,
        },
        "documents": [_doc()],
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------- outcome ------


class TestAnalysisOutcome:
    def test_succeeded_requires_stance_and_no_reason(self) -> None:
        out = AnalysisOutcome(
            analysis_status=AnalysisStatus.SUCCEEDED, stance=Stance.NEUTRAL
        )
        assert out.reason_code is None

    @pytest.mark.parametrize(
        "status, reason",
        [
            (
                AnalysisStatus.INSUFFICIENT,
                ReasonCode.LATEST_FINANCIAL_PERIOD_UNAVAILABLE,
            ),
            (AnalysisStatus.FAILED, ReasonCode.LLM_PROVIDER_TIMEOUT),
        ],
    )
    def test_non_success_has_null_stance_and_reason(
        self, status: AnalysisStatus, reason: ReasonCode
    ) -> None:
        out = AnalysisOutcome(analysis_status=status, reason_code=reason)
        assert out.stance is None

    @pytest.mark.parametrize(
        "payload",
        [
            {"analysis_status": "SUCCEEDED"},
            {
                "analysis_status": "SUCCEEDED",
                "stance": "BULLISH",
                "reason_code": "PIPELINE_ERROR",
            },
            {
                "analysis_status": "INSUFFICIENT",
                "stance": "BEARISH",
                "reason_code": "PRICE_STALE",
            },
            {"analysis_status": "INSUFFICIENT"},
            {
                "analysis_status": "FAILED",
                "reason_code": "PIPELINE_ERROR",
                "override_reason": "DEBT_DEFAULT",
            },
        ],
        ids=[
            "no-stance",
            "reason-on-success",
            "stance-on-insufficient",
            "no-reason",
            "override-on-failure",
        ],
    )
    def test_contract_violations_rejected(self, payload: dict) -> None:
        with pytest.raises(ValidationError):
            AnalysisOutcome.model_validate(payload)

    def test_provider_failure_cannot_be_disguised_as_insufficient(self) -> None:
        """D-001: NEWS_FETCH_FAILED is a system failure, never a research result."""
        with pytest.raises(ValidationError, match="belongs to status FAILED"):
            AnalysisOutcome(
                analysis_status=AnalysisStatus.INSUFFICIENT,
                reason_code=ReasonCode.NEWS_FETCH_FAILED,
            )

    def test_override_reason_allowed_on_success(self) -> None:
        out = AnalysisOutcome(
            analysis_status=AnalysisStatus.SUCCEEDED,
            stance=Stance.BEARISH,
            override_reason=OverrideReason.GUIDANCE_CUT_MATERIAL,
        )
        assert out.override_reason is OverrideReason.GUIDANCE_CUT_MATERIAL


class TestReasonCodes:
    def test_every_code_has_exactly_one_status(self) -> None:
        assert set(REASON_CODE_STATUS) == set(ReasonCode)
        for code in ReasonCode:
            assert code.status is REASON_CODE_STATUS[code]

    def test_system_failures_are_failed(self) -> None:
        failed = {c for c in ReasonCode if c.status is AnalysisStatus.FAILED}
        assert {
            ReasonCode.PRICE_FETCH_FAILED,
            ReasonCode.FINANCIALS_FETCH_FAILED,
            ReasonCode.NEWS_FETCH_FAILED,
            ReasonCode.LLM_PROVIDER_TIMEOUT,
            ReasonCode.LLM_SCHEMA_INVALID,
            ReasonCode.LLM_REFUSAL,
            ReasonCode.LLM_OUTPUT_TRUNCATED,
            ReasonCode.CITATION_COVERAGE_FAILED,
            ReasonCode.PIPELINE_ERROR,
        } == failed

    def test_no_code_maps_to_succeeded(self) -> None:
        assert AnalysisStatus.SUCCEEDED not in REASON_CODE_STATUS.values()


# ---------------------------------------------------------- findings -----


class TestFact:
    def test_numeric_fact_must_be_fully_typed(self) -> None:
        with pytest.raises(ValidationError, match="metric, unit and period"):
            Fact(value=12.0)

    def test_numeric_fact_ok(self) -> None:
        fact = Fact(
            metric="revenue",
            value=-2,
            unit=Unit.PERCENT,
            period="FY2026-Q1",
            comparison=Comparison.YEAR_OVER_YEAR,
        )
        assert fact.is_numeric

    def test_non_numeric_fact_ok(self) -> None:
        assert not Fact().is_numeric

    @pytest.mark.parametrize("period", ["2026-Q1", "FY26-Q1", "FY2026-Q5", "FY2026Q1"])
    def test_period_pattern(self, period: str) -> None:
        with pytest.raises(ValidationError):
            Fact(period=period)


class TestRawFinding:
    def test_requires_source_and_quote_fields(self) -> None:
        with pytest.raises(ValidationError):
            RawFinding.model_validate(
                {"label": "N1", "statement": "x", "interpretation": INTERP.model_dump()}
            )

    def test_label_pattern(self) -> None:
        with pytest.raises(ValidationError):
            RawFinding(
                label="finding-1",
                document_id="doc-1",
                statement="s",
                claimed_quote="q",
                interpretation=INTERP,
            )

    def test_extra_fields_forbidden(self) -> None:
        with pytest.raises(ValidationError):
            RawFinding.model_validate(
                {
                    "label": "N1",
                    "document_id": "doc-1",
                    "statement": "s",
                    "claimed_quote": "q",
                    "interpretation": INTERP.model_dump(),
                    "stance": "BULLISH",
                }
            )


class TestVerifiedFinding:
    def _kwargs(self, **overrides: object) -> dict:
        base: dict = {
            "label": "N1",
            "document_id": "doc-1",
            "statement": "Revenue increased 12%.",
            "fact": Fact(
                metric="revenue",
                value=12,
                unit=Unit.PERCENT,
                period="FY2026-Q1",
                comparison=Comparison.YEAR_OVER_YEAR,
            ),
            "interpretation": INTERP,
            "source_text": "Revenue increased 12%",
            "span_start": 0,
            "span_end": 21,
            "match_method": MatchMethod.EXACT,
            "match_score": 100.0,
            "verification_status": VerificationStatus.NUMERIC_VERIFIED,
        }
        base.update(overrides)
        return base

    def test_valid(self) -> None:
        assert VerifiedFinding(**self._kwargs()).weight is None

    @pytest.mark.parametrize(
        "overrides, message",
        [
            (
                {"verification_status": VerificationStatus.REJECTED},
                "cannot carry status REJECTED",
            ),
            ({"match_method": MatchMethod.NONE}, "must have a match method"),
            (
                {"verification_status": VerificationStatus.STRUCTURED},
                "STRUCTURED status",
            ),
            ({"match_method": MatchMethod.STRUCTURED}, "STRUCTURED status"),
            ({"span_start": 21, "span_end": 21}, "greater than span_start"),
            ({"fact": Fact()}, "requires a numeric fact"),
        ],
    )
    def test_inconsistent_acceptance_rejected(
        self, overrides: dict, message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            VerifiedFinding(**self._kwargs(**overrides))

    def test_frozen(self) -> None:
        finding = VerifiedFinding(**self._kwargs())
        with pytest.raises(ValidationError):
            finding.weight = 1.0  # type: ignore[misc]


class TestRejectedFinding:
    def test_reason_required(self) -> None:
        with pytest.raises(ValidationError):
            RejectedFinding.model_validate(
                {"label": "N1", "document_id": "doc-1", "statement": "s"}
            )

    def test_reason_typed(self) -> None:
        with pytest.raises(ValidationError):
            RejectedFinding(
                label="N1",
                document_id="doc-1",
                statement="s",
                reject_reason="LLM_SAID_SO",  # type: ignore[arg-type]
            )

    def test_valid(self) -> None:
        rejected = RejectedFinding(
            label="N1",
            document_id="doc-1",
            statement="s",
            reject_reason=RejectReason.VALUE_NOT_IN_SPAN,
        )
        assert rejected.detail == {}


# -------------------------------------------------------- instrument -----


class TestInstrument:
    def _kwargs(self, **overrides: object) -> dict:
        base: dict = {
            "ticker": "AAPL",
            "mic": "XNAS",
            "cik": "0000320193",
            "exchange": "Nasdaq",
            "company_name": "Apple Inc.",
            "currency": "USD",
            "timezone": "America/New_York",
            "fiscal_year_end_month": 9,
            "fiscal_calendar": FiscalCalendar.WEEK_52_53,
            "sec_filer_category": FilerCategory.LARGE_ACCELERATED,
            "active_from": date(2026, 8, 23),
        }
        base.update(overrides)
        return base

    def test_valid(self) -> None:
        assert Instrument(**self._kwargs()).active_to is None

    @pytest.mark.parametrize(
        "overrides",
        [
            {"timezone": "Mars/Olympus"},
            {"cik": "320193"},
            {"mic": "NASDAQ"},
            {"ticker": "aapl"},
            {"currency": "US"},
            {"fiscal_year_end_month": 13},
            {"active_to": date(2026, 8, 22)},
        ],
        ids=["tz", "cik", "mic", "ticker", "currency", "month", "window"],
    )
    def test_invalid(self, overrides: dict) -> None:
        with pytest.raises(ValidationError):
            Instrument(**self._kwargs(**overrides))

    def test_ref_cik_optional(self) -> None:
        assert InstrumentRef(ticker="AAPL", mic="XNAS").cik is None


# ----------------------------------------------------------- snapshots ---


class TestSnapshots:
    def test_price_ok_needs_data(self) -> None:
        with pytest.raises(ValidationError, match="requires close data"):
            PriceSnapshot(status=PriceStatus.OK, provider="p")

    def test_price_failure_carries_no_data(self) -> None:
        with pytest.raises(ValidationError, match="must carry no data"):
            PriceSnapshot(
                status=PriceStatus.FETCH_FAILED,
                provider="p",
                session_date=date(2026, 5, 19),
                raw_close=1.0,
                adj_close=1.0,
            )

    def test_price_stale_keeps_data(self) -> None:
        snap = PriceSnapshot(
            status=PriceStatus.STALE,
            provider="p",
            session_date=date(2026, 5, 1),
            raw_close=1.0,
            adj_close=1.0,
        )
        assert snap.status is PriceStatus.STALE

    def test_financials_ok_requires_expected_period(self) -> None:
        with pytest.raises(ValidationError, match="requires the expected period"):
            FinancialsSnapshot(
                status=FinancialsStatus.OK,
                provider="p",
                expected_period="FY2026-Q2",
                available_period="FY2026-Q1",
            )

    def test_financials_unavailable_has_no_facts(self) -> None:
        with pytest.raises(ValidationError, match="require status OK"):
            FinancialsSnapshot(
                status=FinancialsStatus.UNAVAILABLE,
                provider="p",
                expected_period="FY2026-Q2",
                facts=[
                    Fact(
                        metric="revenue",
                        value=1,
                        unit=Unit.PERCENT,
                        period="FY2026-Q2",
                        comparison=Comparison.YEAR_OVER_YEAR,
                    )
                ],
            )

    def test_financials_ok_requires_provenance(self) -> None:
        with pytest.raises(ValidationError, match="accession"):
            FinancialsSnapshot(
                status=FinancialsStatus.OK,
                provider="p",
                expected_period="FY2026-Q2",
                available_period="FY2026-Q2",
            )

    def test_news_counts(self) -> None:
        kwargs = {
            "provider": "p",
            "lookback_days": 7,
            "window_start": AS_OF - timedelta(days=7),
            "window_end": AS_OF,
        }
        with pytest.raises(ValidationError, match="article_count 0"):
            NewsSnapshot(status=NewsStatus.EMPTY, article_count=3, **kwargs)
        with pytest.raises(ValidationError, match="at least one article"):
            NewsSnapshot(status=NewsStatus.OK, article_count=0, **kwargs)
        with pytest.raises(ValidationError, match="no articles"):
            NewsSnapshot(status=NewsStatus.FETCH_FAILED, article_count=1, **kwargs)
        with pytest.raises(ValidationError, match="after window_start"):
            NewsSnapshot(
                status=NewsStatus.EMPTY,
                article_count=0,
                provider="p",
                lookback_days=7,
                window_start=AS_OF,
                window_end=AS_OF,
            )

    def test_naive_datetimes_rejected(self) -> None:
        with pytest.raises(ValidationError):
            NewsSnapshot(
                status=NewsStatus.EMPTY,
                provider="p",
                lookback_days=7,
                window_start=datetime(2026, 5, 13),
                window_end=AS_OF,
                article_count=0,
            )


# ------------------------------------------------------------ documents --


class TestSourceDocument:
    def test_hash_must_match_text(self) -> None:
        with pytest.raises(ValidationError, match="content_hash does not match"):
            SourceDocument.model_validate(_doc(content_hash="0" * 64))

    def test_canonical_text_whitespace_is_preserved(self) -> None:
        """Span offsets depend on the exact text; validation must not strip it."""
        text = "  leading and trailing matter \n"
        doc = SourceDocument.model_validate(_doc(text))
        assert doc.canonical_text == text

    def test_retrieved_before_first_seen_rejected(self) -> None:
        with pytest.raises(ValidationError, match="cannot precede first_seen_at"):
            SourceDocument.model_validate(_doc(retrieved_at=AS_OF - timedelta(days=2)))

    def test_dedup_group_required_for_non_original(self) -> None:
        with pytest.raises(ValidationError, match="needs a group id"):
            SourceDocument.model_validate(_doc(dedup_class=DedupClass.SYNDICATED))

    def test_http_url_rejected(self) -> None:
        with pytest.raises(ValidationError, match="https"):
            SourceDocument.model_validate(_doc(canonical_url="http://example.com/a"))

    def test_metadata_only_document(self) -> None:
        doc = SourceDocument.model_validate(_doc(canonical_text=None))
        assert doc.canonical_text is None


class TestEvidencePack:
    def test_valid_and_lookup(self) -> None:
        pack = EvidencePack.model_validate(_pack())
        assert pack.document("doc-1").label == "D1"
        with pytest.raises(KeyError):
            pack.document("missing")

    def test_duplicate_labels_rejected(self) -> None:
        docs = [_doc(), _doc(document_id="doc-2")]
        with pytest.raises(ValidationError, match="labels must be unique"):
            EvidencePack.model_validate(_pack(documents=docs))

    def test_duplicate_ids_rejected(self) -> None:
        docs = [_doc(), _doc(label="D2")]
        with pytest.raises(ValidationError, match="document_id values must be unique"):
            EvidencePack.model_validate(_pack(documents=docs))

    def test_filing_document_must_exist_and_be_a_filing(self) -> None:
        financials = {
            "status": "OK",
            "provider": "synthetic_fixture",
            "expected_period": "FY2026-Q2",
            "available_period": "FY2026-Q2",
            "accession_no": "0000320193-26-900013",
            "filed_at": date(2026, 5, 1),
            "filing_document_id": "doc-9",
        }
        with pytest.raises(ValidationError, match="is not in the pack"):
            EvidencePack.model_validate(_pack(financials=financials))
        financials["filing_document_id"] = "doc-1"
        with pytest.raises(ValidationError, match="must be a REGULATORY_FILING"):
            EvidencePack.model_validate(_pack(financials=financials))

    def test_unknown_dedup_group_rejected(self) -> None:
        docs = [_doc(dedup_class=DedupClass.INDEPENDENT, dedup_group_id="ghost")]
        with pytest.raises(ValidationError, match="is unknown"):
            EvidencePack.model_validate(_pack(documents=docs))

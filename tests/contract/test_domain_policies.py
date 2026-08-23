"""Contract tests for the tracked policy files under domain/ (checklist C)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from core.models import (
    AnalysisStatus,
    FilerCategory,
    Materiality,
    OverrideReason,
    ReasonCode,
    SourceType,
    VerificationStatus,
)
from core.policies import (
    DOMAIN_DIR,
    FreshnessPolicy,
    LicensingMatrix,
    SourcePolicy,
    Universe,
    load_freshness_policy,
    load_licensing_matrix,
    load_policy,
    load_source_policy,
    load_universe,
)

MVP_TICKERS = {
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "WMT",
    "JPM",
    "JNJ",
    "PG",
}


@pytest.fixture(scope="module")
def universe() -> Universe:
    return load_universe()


@pytest.fixture(scope="module")
def source_policy() -> SourcePolicy:
    return load_source_policy()


@pytest.fixture(scope="module")
def freshness() -> FreshnessPolicy:
    return load_freshness_policy()


@pytest.fixture(scope="module")
def licensing() -> LicensingMatrix:
    return load_licensing_matrix()


def _raw(name: str) -> dict:
    with (DOMAIN_DIR / name).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


# ------------------------------------------------------------ universe ----


class TestUniverse:
    def test_ten_fixed_us_instruments(self, universe: Universe) -> None:
        assert universe.version == "universe@v1"
        assert {i.ticker for i in universe.instruments} == MVP_TICKERS
        assert len(universe.instruments) == 10

    def test_identity_fields(self, universe: Universe) -> None:
        for inst in universe.instruments:
            assert inst.mic in {"XNAS", "XNYS"}
            assert inst.cik is not None and len(inst.cik) == 10
            assert inst.currency == "USD"
            assert inst.timezone == "America/New_York"
            assert inst.sec_filer_category is FilerCategory.LARGE_ACCELERATED

    def test_wmt_is_listed_on_nasdaq(self, universe: Universe) -> None:
        """SEC submissions report Walmart's exchange as Nasdaq (verified 2026-08-23)."""
        assert universe.resolve("WMT", "XNAS") is not None
        assert universe.resolve("WMT", "XNYS") is None

    def test_exact_resolution_requires_ticker_and_mic(self, universe: Universe) -> None:
        assert universe.resolve("AAPL", "XNAS") is not None
        assert universe.resolve("AAPL", "XNYS") is None
        assert universe.resolve("XOM", "XNYS") is None

    def test_resolution_respects_active_window(self, universe: Universe) -> None:
        assert universe.resolve("AAPL", "XNAS", on=date(2026, 8, 23)) is not None
        assert universe.resolve("AAPL", "XNAS", on=date(2026, 1, 1)) is None

    def test_duplicate_identity_rejected(self) -> None:
        raw = _raw("universe.yaml")
        raw["instruments"].append(dict(raw["instruments"][0]))
        with pytest.raises(ValidationError, match="unique"):
            Universe.model_validate(raw)


# ------------------------------------------------------- source policy ----


class TestSourcePolicy:
    def test_versions(self, source_policy: SourcePolicy) -> None:
        assert source_policy.version == "source_policy@v1"
        assert source_policy.rubric_version == "rubric@v1"

    def test_reliability_table_matches_rubric(
        self, source_policy: SourcePolicy
    ) -> None:
        expected = {
            SourceType.REGULATORY_FILING: 1.00,
            SourceType.COMPANY_IR: 0.95,
            SourceType.TRANSCRIPT: 0.85,
            SourceType.LICENSED_NEWS: 0.70,
            SourceType.GENERAL_NEWS: 0.50,
            SourceType.ANALYST_COMMENTARY: 0.35,
            SourceType.MARKET_DATA: 0.0,
        }
        for source_type, weight in expected.items():
            assert source_policy.reliability_weight(source_type) == weight

    def test_market_data_is_not_evidence(self, source_policy: SourcePolicy) -> None:
        assert not source_policy.source_reliability[SourceType.MARKET_DATA].accepted

    @pytest.mark.parametrize(
        "age, weight",
        [
            (0, 1.0),
            (2, 1.0),
            (3, 0.8),
            (7, 0.8),
            (8, 0.5),
            (30, 0.5),
            (31, 0.25),
            (400, 0.25),
        ],
    )
    def test_recency_buckets(
        self, source_policy: SourcePolicy, age: int, weight: float
    ) -> None:
        assert source_policy.recency_weight(age) == weight

    def test_financial_statement_recency(self, source_policy: SourcePolicy) -> None:
        assert source_policy.recency_weight(None) == 1.0

    def test_negative_age_rejected(self, source_policy: SourcePolicy) -> None:
        with pytest.raises(ValueError, match="negative"):
            source_policy.recency_weight(-1)

    def test_verification_and_materiality_weights(
        self, source_policy: SourcePolicy
    ) -> None:
        assert source_policy.verification_level[VerificationStatus.STRUCTURED] == 1.0
        assert (
            source_policy.verification_level[VerificationStatus.NUMERIC_VERIFIED]
            == 0.95
        )
        assert source_policy.verification_level[VerificationStatus.GROUNDED] == 0.80
        assert source_policy.verification_level[VerificationStatus.REJECTED] == 0.0
        assert source_policy.materiality[Materiality.HIGH] == 1.0
        assert source_policy.materiality[Materiality.MEDIUM] == 0.6
        assert source_policy.materiality[Materiality.LOW] == 0.0

    def test_rubric_worked_example_weights(self, source_policy: SourcePolicy) -> None:
        """Rubric §9 case A: structured fact 1.0; MEDIUM launch from IR 0.456."""
        structured = source_policy.finding_weight(
            source_type=SourceType.REGULATORY_FILING,
            age_days=None,
            verification=VerificationStatus.STRUCTURED,
            materiality=Materiality.HIGH,
        )
        launch = source_policy.finding_weight(
            source_type=SourceType.COMPANY_IR,
            age_days=1,
            verification=VerificationStatus.GROUNDED,
            materiality=Materiality.MEDIUM,
        )
        assert structured == 1.0
        assert launch == 0.456

    def test_zero_weight_paths(self, source_policy: SourcePolicy) -> None:
        kwargs = {
            "source_type": SourceType.LICENSED_NEWS,
            "age_days": 1,
            "verification": VerificationStatus.NUMERIC_VERIFIED,
        }
        assert (
            source_policy.finding_weight(materiality=Materiality.LOW, **kwargs) == 0.0
        )
        assert (
            source_policy.finding_weight(
                source_type=SourceType.MARKET_DATA,
                age_days=1,
                verification=VerificationStatus.GROUNDED,
                materiality=Materiality.HIGH,
            )
            == 0.0
        )
        assert (
            source_policy.finding_weight(
                source_type=SourceType.LICENSED_NEWS,
                age_days=1,
                verification=VerificationStatus.REJECTED,
                materiality=Materiality.HIGH,
            )
            == 0.0
        )

    def test_primary_levels(self, source_policy: SourcePolicy) -> None:
        assert source_policy.is_primary(SourceType.REGULATORY_FILING)
        assert source_policy.is_primary(SourceType.COMPANY_IR)
        assert not source_policy.is_primary(SourceType.TRANSCRIPT)
        assert not source_policy.is_primary(SourceType.LICENSED_NEWS)

    def test_thresholds(self, source_policy: SourcePolicy) -> None:
        assert source_policy.dominance.ratio_threshold == 0.65
        assert source_policy.dominance.min_material_findings_on_dominant_side == 1
        assert source_policy.single_fact_override.guidance_cut_threshold_percent == 20
        assert source_policy.single_fact_override.allowed_source_levels == [1, 2]
        assert (
            source_policy.single_fact_override.required_materiality is Materiality.HIGH
        )
        assert set(source_policy.single_fact_override.reasons) == set(OverrideReason)
        assert source_policy.conflict.same_metric_window_hours == 48

    @pytest.mark.parametrize(
        "mutate, message",
        [
            (lambda r: r["materiality"].update({"LOW": 0.1}), "LOW materiality"),
            (
                lambda r: r["verification_level"].update({"REJECTED": 0.5}),
                "zero weight",
            ),
            (lambda r: r["recency"].reverse(), "open-ended"),
            (
                lambda r: r["recency"].insert(1, {"max_age_days": 2, "weight": 0.9}),
                "increasing",
            ),
            (lambda r: r["source_reliability"].pop("TRANSCRIPT"), "missing"),
            (
                lambda r: r["single_fact_override"]["reasons"].pop("DEBT_DEFAULT"),
                "without a definition",
            ),
            (
                lambda r: r["dominance"].update({"ratio_threshold": 0.5}),
                "greater than 0.5",
            ),
        ],
        ids=[
            "low-weighted",
            "rejected-weighted",
            "bucket-order",
            "bucket-dup",
            "missing-type",
            "missing-override",
            "threshold",
        ],
    )
    def test_invalid_policy_rejected(self, mutate, message: str) -> None:
        raw = _raw("source_policy.yaml")
        mutate(raw)
        with pytest.raises(ValidationError, match=message):
            SourcePolicy.model_validate(raw)


# ----------------------------------------------------- freshness policy ---


class TestFreshnessPolicy:
    def test_hard_requirement_codes(self, freshness: FreshnessPolicy) -> None:
        assert freshness.price.stale_reason_code is ReasonCode.PRICE_STALE
        assert freshness.price.unavailable_reason_code is ReasonCode.PRICE_UNAVAILABLE
        assert (
            freshness.financials.unavailable_reason_code
            is ReasonCode.LATEST_FINANCIAL_PERIOD_UNAVAILABLE
        )

    def test_provider_failures_are_failed_status(
        self, freshness: FreshnessPolicy
    ) -> None:
        for code in (
            freshness.price.fetch_failure_reason_code,
            freshness.financials.fetch_failure_reason_code,
            freshness.news.fetch_failure_reason_code,
        ):
            assert code.status is AnalysisStatus.FAILED

    def test_thresholds(self, freshness: FreshnessPolicy) -> None:
        assert freshness.price.max_age_sessions == 1
        assert (
            freshness.financials.filing_deadline_days["large_accelerated"].quarterly
            == 40
        )
        assert (
            freshness.financials.filing_deadline_days["large_accelerated"].annual == 60
        )
        assert freshness.financials.processing_grace_days == 5
        assert freshness.news.lookback_days == 7
        assert freshness.news.empty_search_is_valid is True
        assert set(freshness.financials.filing_deadline_days) == {
            c.value for c in FilerCategory
        }

    def test_wrong_status_code_rejected(self) -> None:
        raw = _raw("freshness_policy.yaml")
        raw["news"]["fetch_failure_reason_code"] = "NO_ACCEPTED_FINDINGS"
        with pytest.raises(ValidationError, match="must map to FAILED"):
            FreshnessPolicy.model_validate(raw)

    def test_empty_search_must_stay_valid(self) -> None:
        raw = _raw("freshness_policy.yaml")
        raw["news"]["empty_search_is_valid"] = False
        with pytest.raises(ValidationError, match="valid input"):
            FreshnessPolicy.model_validate(raw)


# ----------------------------------------------------- licensing matrix ---


class TestLicensingMatrix:
    def test_required_providers_present(self, licensing: LicensingMatrix) -> None:
        assert {
            "sec_edgar",
            "finnhub_news",
            "finnhub_price",
            "yfinance",
            "llm_primary",
            "synthetic_fixture",
        } <= set(licensing.policies)

    def test_production_requires_confirmed_review(
        self, licensing: LicensingMatrix
    ) -> None:
        for key, policy in licensing.policies.items():
            if "production" in policy.environments:
                assert policy.review_status == "CONFIRMED", key

    def test_yfinance_is_development_only(self, licensing: LicensingMatrix) -> None:
        assert licensing.policy("yfinance").environments == ["development"]
        assert not licensing.policy("yfinance").commercial_display_allowed

    def test_news_never_stores_full_text(self, licensing: LicensingMatrix) -> None:
        news = licensing.policy("finnhub_news")
        assert not news.full_text_allowed
        assert "full_text" not in news.stored_fields
        assert news.attribution_required

    def test_llm_never_stores_prompts(self, licensing: LicensingMatrix) -> None:
        llm = licensing.policy("llm_primary")
        assert not llm.full_text_allowed
        assert "parsed_output" in llm.stored_fields

    def test_unknown_policy_fails_closed(self, licensing: LicensingMatrix) -> None:
        with pytest.raises(KeyError):
            licensing.policy("unlicensed_scraper")

    @pytest.mark.parametrize(
        "mutate, message",
        [
            (
                lambda r: r["policies"]["finnhub_news"]["environments"].append(
                    "production"
                ),
                "CONFIRMED",
            ),
            (
                lambda r: r["policies"]["sec_edgar"].update({"reviewed_on": None}),
                "reviewed_on",
            ),
            (
                lambda r: r["policies"]["finnhub_news"].update(
                    {"attribution_text": None}
                ),
                "attribution_text",
            ),
            (
                lambda r: r["policies"]["finnhub_news"]["stored_fields"].append(
                    "full_text"
                ),
                "full_text stored",
            ),
            (
                lambda r: r["policies"]["sec_edgar"]["environments"].append("staging"),
                "unknown environments",
            ),
        ],
        ids=[
            "unconfirmed-prod",
            "confirmed-no-date",
            "attribution",
            "full-text",
            "env",
        ],
    )
    def test_invalid_matrix_rejected(self, mutate, message: str) -> None:
        raw = _raw("licensing_matrix.yaml")
        mutate(raw)
        with pytest.raises(ValidationError, match=message):
            LicensingMatrix.model_validate(raw)


# ------------------------------------------------------------- loader -----


class TestLoader:
    def test_non_mapping_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.yaml"
        path.write_text("- just\n- a list\n", encoding="utf-8")
        with pytest.raises(ValueError, match="top-level mapping"):
            load_policy(path, Universe)

    def test_oversized_file_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "huge.yaml"
        path.write_text("version: universe@v1\n" + "#" * 1_000_001, encoding="utf-8")
        with pytest.raises(ValueError, match="exceeds"):
            load_policy(path, Universe)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_policy(tmp_path / "missing.yaml", Universe)

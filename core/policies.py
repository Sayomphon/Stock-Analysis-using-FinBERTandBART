"""core/policies.py — typed access to the versioned domain policy files.

The YAML files under ``domain/`` are tracked contracts (AGENTS.md priority 2).
This module validates them at the trust boundary and exposes the few pure
lookups the pipeline needs: source reliability, recency, verification and
materiality weights (rubric §4.2), the dominance/override/conflict thresholds
(rubric §4.3, §5), freshness thresholds (rubric §3) and licensing rules.

No decision logic beyond the weight product lives here; Gate rules belong in
core/gate.py. Files are read once per call — callers cache as needed.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import Field, model_validator

from core.models import (
    AnalysisStatus,
    Instrument,
    Materiality,
    OverrideReason,
    ReasonCode,
    SourceType,
    StrictModel,
    VerificationStatus,
)

DOMAIN_DIR = Path(__file__).resolve().parent.parent / "domain"
MAX_POLICY_BYTES = 1_000_000  # policy files are small; refuse anything bigger

_ModelT = TypeVar("_ModelT", bound=StrictModel)

# =========================================================== loading ======


def load_policy(path: Path, model: type[_ModelT]) -> _ModelT:
    """Parse ``path`` with ``yaml.safe_load`` and validate it as ``model``.

    Raises ``ValueError`` when the file is too large, not a mapping, or
    fails validation; the Pydantic error message names the offending field.
    """
    if path.stat().st_size > MAX_POLICY_BYTES:
        raise ValueError(f"{path.name} exceeds {MAX_POLICY_BYTES} bytes")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} must contain a top-level mapping")
    return model.model_validate(data)


# ============================================================ universe ====


class Universe(StrictModel):
    """domain/universe.yaml — the fixed MVP instrument allowlist."""

    version: str = Field(pattern=r"^universe@v\d+$")
    market: str = Field(pattern=r"^[A-Z]{2}$")
    loaded_for: str = Field(min_length=1, max_length=64)
    instruments: list[Instrument] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def _unique_identity(self) -> Universe:
        keys = [(i.ticker, i.mic) for i in self.instruments]
        if len(set(keys)) != len(keys):
            raise ValueError("ticker + mic must be unique within the universe")
        ciks = [i.cik for i in self.instruments if i.cik is not None]
        if len(set(ciks)) != len(ciks):
            raise ValueError("cik must be unique within the universe")
        return self

    def resolve(
        self, ticker: str, mic: str, on: date | None = None
    ) -> Instrument | None:
        """Exact resolution (rubric H1): ticker + MIC, active on ``on``."""
        for inst in self.instruments:
            if inst.ticker != ticker or inst.mic != mic:
                continue
            if on is not None and (
                on < inst.active_from
                or (inst.active_to is not None and on > inst.active_to)
            ):
                return None
            return inst
        return None


# ======================================================= source policy ====


class SourceReliability(StrictModel):
    level: int | None = Field(default=None, ge=1, le=9)
    weight: float | None = Field(default=None, ge=0.0, le=1.0)
    accepted: bool

    @model_validator(mode="after")
    def _accepted_has_weight(self) -> SourceReliability:
        if self.accepted and (self.weight is None or self.level is None):
            raise ValueError("an accepted source type needs a level and a weight")
        return self


class RecencyBucket(StrictModel):
    max_age_days: int | None = Field(default=None, ge=0)
    weight: float = Field(ge=0.0, le=1.0)


class Corroboration(StrictModel):
    secondary_levels: list[int] = Field(min_length=1)
    min_independent_sources: int = Field(ge=1)


class DominanceRule(StrictModel):
    ratio_threshold: float = Field(gt=0.5, le=1.0)
    epsilon: float = Field(gt=0.0, lt=1e-3)
    min_material_findings_on_dominant_side: int = Field(ge=1)


class SingleFactOverride(StrictModel):
    allowed_source_levels: list[int] = Field(min_length=1)
    required_materiality: Materiality
    reasons: dict[OverrideReason, str]
    guidance_cut_threshold_percent: float = Field(gt=0.0, le=100.0)

    @model_validator(mode="after")
    def _every_reason_documented(self) -> SingleFactOverride:
        missing = set(OverrideReason) - set(self.reasons)
        if missing:
            raise ValueError(
                f"override reasons without a definition: {sorted(missing)}"
            )
        return self


class ConflictRule(StrictModel):
    same_metric_window_hours: int = Field(ge=1, le=24 * 30)


class SourcePolicy(StrictModel):
    """domain/source_policy.yaml — weights and thresholds of rubric §4-§5."""

    version: str = Field(pattern=r"^source_policy@v\d+$")
    rubric_version: str = Field(pattern=r"^rubric@v\d+$")
    source_reliability: dict[SourceType, SourceReliability]
    recency: list[RecencyBucket] = Field(min_length=1)
    financial_statement_recency_weight: float = Field(ge=0.0, le=1.0)
    verification_level: dict[VerificationStatus, float]
    materiality: dict[Materiality, float]
    primary_levels: list[int] = Field(min_length=1)
    corroboration: Corroboration
    dominance: DominanceRule
    single_fact_override: SingleFactOverride
    conflict: ConflictRule

    @model_validator(mode="after")
    def _complete_and_ordered(self) -> SourcePolicy:
        for enum, table, name in (
            (SourceType, self.source_reliability, "source_reliability"),
            (VerificationStatus, self.verification_level, "verification_level"),
            (Materiality, self.materiality, "materiality"),
        ):
            missing = set(enum) - set(table)
            if missing:
                raise ValueError(
                    f"{name} is missing {sorted(m.value for m in missing)}"
                )
        if self.verification_level[VerificationStatus.REJECTED] != 0.0:
            raise ValueError("REJECTED findings must carry zero weight")
        if self.materiality[Materiality.LOW] != 0.0:
            raise ValueError("LOW materiality must carry zero weight (not material)")
        limits = [b.max_age_days for b in self.recency]
        if limits[-1] is not None or None in limits[:-1]:
            raise ValueError("exactly the last recency bucket must be open-ended")
        finite = [d for d in limits if d is not None]
        if finite != sorted(finite) or len(set(finite)) != len(finite):
            raise ValueError("recency buckets must have strictly increasing limits")
        return self

    # ---------------------------------------------------------- lookups --

    def reliability_weight(self, source_type: SourceType) -> float:
        """Weight of a source type; 0.0 when the type is not accepted."""
        entry = self.source_reliability[source_type]
        return entry.weight if entry.accepted and entry.weight is not None else 0.0

    def source_level(self, source_type: SourceType) -> int | None:
        return self.source_reliability[source_type].level

    def recency_weight(self, age_days: int | None) -> float:
        """Recency weight for a document ``age_days`` old at ``as_of``.

        ``None`` means "financial statement for the latest expected period",
        which is weighted by data period rather than document age.
        """
        if age_days is None:
            return self.financial_statement_recency_weight
        if age_days < 0:
            raise ValueError("age_days cannot be negative")
        for bucket in self.recency:
            if bucket.max_age_days is None or age_days <= bucket.max_age_days:
                return bucket.weight
        raise AssertionError("unreachable: last recency bucket is open-ended")

    def finding_weight(
        self,
        *,
        source_type: SourceType,
        age_days: int | None,
        verification: VerificationStatus,
        materiality: Materiality,
    ) -> float:
        """materiality * source_reliability * recency * verification (rubric §4.2).

        Returns 0.0 for anything that must not influence the stance: rejected
        findings, non-material (LOW) findings and unaccepted source types.
        """
        return round(
            self.materiality[materiality]
            * self.reliability_weight(source_type)
            * self.recency_weight(age_days)
            * self.verification_level[verification],
            6,
        )

    def is_primary(self, source_type: SourceType) -> bool:
        return self.source_level(source_type) in self.primary_levels


# ==================================================== freshness policy ====


class FilingDeadline(StrictModel):
    quarterly: int = Field(ge=1, le=180)
    annual: int = Field(ge=1, le=180)


class PriceFreshness(StrictModel):
    max_age_sessions: int = Field(ge=1, le=5)
    trading_calendar: str = Field(pattern=r"^[A-Z0-9]{4}$")
    session: dict[str, str]
    stale_reason_code: ReasonCode
    unavailable_reason_code: ReasonCode
    fetch_failure_reason_code: ReasonCode


class FinancialsFreshness(StrictModel):
    filing_deadline_days: dict[str, FilingDeadline]
    processing_grace_days: int = Field(ge=0, le=30)
    period_end_tolerance_days: int = Field(ge=0, le=14)
    accepted_forms: list[str] = Field(min_length=1)
    unavailable_reason_code: ReasonCode
    fetch_failure_reason_code: ReasonCode


class NewsFreshness(StrictModel):
    lookback_days: int = Field(ge=1, le=30)
    empty_search_is_valid: bool
    fetch_failure_reason_code: ReasonCode


class FreshnessBadge(StrictModel):
    current_requires: dict[str, int | bool]


class FreshnessPolicy(StrictModel):
    """domain/freshness_policy.yaml — hard-requirement thresholds (rubric §3)."""

    version: str = Field(pattern=r"^freshness_policy@v\d+$")
    rubric_version: str = Field(pattern=r"^rubric@v\d+$")
    timezone: str
    price: PriceFreshness
    financials: FinancialsFreshness
    news: NewsFreshness
    badge: FreshnessBadge

    @model_validator(mode="after")
    def _reason_codes_have_right_status(self) -> FreshnessPolicy:
        expected = {
            self.price.stale_reason_code: AnalysisStatus.INSUFFICIENT,
            self.price.unavailable_reason_code: AnalysisStatus.INSUFFICIENT,
            self.price.fetch_failure_reason_code: AnalysisStatus.FAILED,
            self.financials.unavailable_reason_code: AnalysisStatus.INSUFFICIENT,
            self.financials.fetch_failure_reason_code: AnalysisStatus.FAILED,
            self.news.fetch_failure_reason_code: AnalysisStatus.FAILED,
        }
        for code, status in expected.items():
            if code.status is not status:
                raise ValueError(f"{code.value} must map to {status.value}")
        if not self.news.empty_search_is_valid:
            raise ValueError("an empty successful news search must stay a valid input")
        return self


# ===================================================== licensing matrix ===


class LicensePolicy(StrictModel):
    provider: str | None = None
    data_types: list[str] = Field(min_length=1)
    storage_allowed: bool
    retention_days: int | None = Field(default=None, ge=1)
    full_text_allowed: bool
    stored_fields: list[str] = Field(min_length=1)
    commercial_display_allowed: bool
    redistribution_allowed: bool
    attribution_required: bool
    attribution_text: str | None = None
    environments: list[str] = Field(min_length=1)
    access_policy: dict[str, int | bool] | None = None
    terms_url: str | None = None
    review_status: str = Field(pattern=r"^(CONFIRMED|UNCONFIRMED)$")
    reviewed_on: date | None = None

    @model_validator(mode="after")
    def _consistent(self) -> LicensePolicy:
        unknown = set(self.environments) - {"development", "ci", "production"}
        if unknown:
            raise ValueError(f"unknown environments: {sorted(unknown)}")
        if "production" in self.environments and self.review_status != "CONFIRMED":
            raise ValueError("production use requires review_status CONFIRMED")
        if self.review_status == "CONFIRMED" and self.reviewed_on is None:
            raise ValueError("CONFIRMED policies must record reviewed_on")
        if self.attribution_required and not self.attribution_text:
            raise ValueError("attribution_required needs attribution_text")
        if self.full_text_allowed and "full_text" not in self.stored_fields:
            raise ValueError("full_text_allowed implies full_text in stored_fields")
        if not self.full_text_allowed and "full_text" in self.stored_fields:
            raise ValueError("full_text stored while full_text_allowed is false")
        return self


class LicensingMatrix(StrictModel):
    """domain/licensing_matrix.yaml — storage/display/retention per provider."""

    version: str = Field(pattern=r"^licensing_matrix@v\d+$")
    policies: dict[str, LicensePolicy] = Field(min_length=1)

    def policy(self, key: str) -> LicensePolicy:
        """Return the policy for ``key`` or raise ``KeyError`` (fail closed)."""
        return self.policies[key]


# ============================================================ helpers =====


def load_universe(path: Path = DOMAIN_DIR / "universe.yaml") -> Universe:
    return load_policy(path, Universe)


def load_source_policy(path: Path = DOMAIN_DIR / "source_policy.yaml") -> SourcePolicy:
    return load_policy(path, SourcePolicy)


def load_freshness_policy(
    path: Path = DOMAIN_DIR / "freshness_policy.yaml",
) -> FreshnessPolicy:
    return load_policy(path, FreshnessPolicy)


def load_licensing_matrix(
    path: Path = DOMAIN_DIR / "licensing_matrix.yaml",
) -> LicensingMatrix:
    return load_policy(path, LicensingMatrix)

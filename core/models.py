"""core/models.py — typed domain contract of the V2 research pipeline.

Closed vocabularies are enums that mirror the PostgreSQL enums in migration
0001. Pydantic models describe the values that cross a trust boundary: the
immutable evidence pack, Pass A output, verifier output and the run outcome.

Invariants the database also enforces (stance only when SUCCEEDED, reason code
on every non-success, typed numeric facts, reject reason on every rejection)
are validated here as well, so an impossible state fails before persistence
and before it can reach a user.

No I/O and no provider imports. Validation only; decision logic lives in
core/gate.py, core/verifier.py and core/policies.py.
"""

from __future__ import annotations

import hashlib
from datetime import date
from enum import StrEnum
from typing import Annotated, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

# ============================================================ outcome =====


class AnalysisStatus(StrEnum):
    """Whether a run produced a research conclusion (rubric §1)."""

    SUCCEEDED = "SUCCEEDED"
    INSUFFICIENT = "INSUFFICIENT"  # a valid research conclusion
    FAILED = "FAILED"  # a system failure — never a research conclusion


class Stance(StrEnum):
    """Direction the verified evidence of this run leans. Not a forecast."""

    BULLISH = "BULLISH"
    NEUTRAL = "NEUTRAL"
    BEARISH = "BEARISH"


class ReasonCode(StrEnum):
    """Mandatory explanation for every non-SUCCEEDED run (rubric §6).

    The split between research insufficiency and system failure is decision
    D-001: a provider or model error is always ``FAILED`` so an outage can
    never be presented as "the evidence was insufficient".
    """

    # --- research insufficiency -> INSUFFICIENT ---------------------------
    INSTRUMENT_NOT_RESOLVED = "INSTRUMENT_NOT_RESOLVED"
    PRICE_UNAVAILABLE = "PRICE_UNAVAILABLE"
    PRICE_STALE = "PRICE_STALE"
    LATEST_FINANCIAL_PERIOD_UNAVAILABLE = "LATEST_FINANCIAL_PERIOD_UNAVAILABLE"
    NO_ACCEPTED_FINDINGS = "NO_ACCEPTED_FINDINGS"
    CONFLICTING_MATERIAL_FACTS = "CONFLICTING_MATERIAL_FACTS"
    # --- system failure -> FAILED -------------------------------------------
    PRICE_FETCH_FAILED = "PRICE_FETCH_FAILED"
    FINANCIALS_FETCH_FAILED = "FINANCIALS_FETCH_FAILED"
    NEWS_FETCH_FAILED = "NEWS_FETCH_FAILED"
    LLM_PROVIDER_TIMEOUT = "LLM_PROVIDER_TIMEOUT"
    LLM_SCHEMA_INVALID = "LLM_SCHEMA_INVALID"
    LLM_REFUSAL = "LLM_REFUSAL"
    LLM_OUTPUT_TRUNCATED = "LLM_OUTPUT_TRUNCATED"
    CITATION_COVERAGE_FAILED = "CITATION_COVERAGE_FAILED"
    PIPELINE_ERROR = "PIPELINE_ERROR"

    @property
    def status(self) -> AnalysisStatus:
        """The only analysis status this code may accompany."""
        return REASON_CODE_STATUS[self]


REASON_CODE_STATUS: dict[ReasonCode, AnalysisStatus] = {
    ReasonCode.INSTRUMENT_NOT_RESOLVED: AnalysisStatus.INSUFFICIENT,
    ReasonCode.PRICE_UNAVAILABLE: AnalysisStatus.INSUFFICIENT,
    ReasonCode.PRICE_STALE: AnalysisStatus.INSUFFICIENT,
    ReasonCode.LATEST_FINANCIAL_PERIOD_UNAVAILABLE: AnalysisStatus.INSUFFICIENT,
    ReasonCode.NO_ACCEPTED_FINDINGS: AnalysisStatus.INSUFFICIENT,
    ReasonCode.CONFLICTING_MATERIAL_FACTS: AnalysisStatus.INSUFFICIENT,
    ReasonCode.PRICE_FETCH_FAILED: AnalysisStatus.FAILED,
    ReasonCode.FINANCIALS_FETCH_FAILED: AnalysisStatus.FAILED,
    ReasonCode.NEWS_FETCH_FAILED: AnalysisStatus.FAILED,
    ReasonCode.LLM_PROVIDER_TIMEOUT: AnalysisStatus.FAILED,
    ReasonCode.LLM_SCHEMA_INVALID: AnalysisStatus.FAILED,
    ReasonCode.LLM_REFUSAL: AnalysisStatus.FAILED,
    ReasonCode.LLM_OUTPUT_TRUNCATED: AnalysisStatus.FAILED,
    ReasonCode.CITATION_COVERAGE_FAILED: AnalysisStatus.FAILED,
    ReasonCode.PIPELINE_ERROR: AnalysisStatus.FAILED,
}


class OverrideReason(StrEnum):
    """Single-fact override triggers (rubric §4.3)."""

    DEBT_DEFAULT = "DEBT_DEFAULT"
    REGULATORY_PENALTY = "REGULATORY_PENALTY"
    CORE_BUSINESS_EXIT = "CORE_BUSINESS_EXIT"
    GUIDANCE_CUT_MATERIAL = "GUIDANCE_CUT_MATERIAL"


# ============================================================ evidence ====


class SourceType(StrEnum):
    """Provenance class of a document; maps to source_policy reliability."""

    REGULATORY_FILING = "REGULATORY_FILING"
    COMPANY_IR = "COMPANY_IR"
    TRANSCRIPT = "TRANSCRIPT"
    LICENSED_NEWS = "LICENSED_NEWS"
    GENERAL_NEWS = "GENERAL_NEWS"
    ANALYST_COMMENTARY = "ANALYST_COMMENTARY"
    MARKET_DATA = "MARKET_DATA"


class VerificationStatus(StrEnum):
    STRUCTURED = "STRUCTURED"  # built by code from XBRL — never touched an LLM
    NUMERIC_VERIFIED = "NUMERIC_VERIFIED"  # grounding + numeric + proximity passed
    GROUNDED = "GROUNDED"  # grounding passed, no numeric claim
    REJECTED = "REJECTED"


class MatchMethod(StrEnum):
    EXACT = "EXACT"
    NORMALIZED = "NORMALIZED"
    FUZZY = "FUZZY"
    STRUCTURED = "STRUCTURED"
    NONE = "NONE"


class RejectReason(StrEnum):
    """Why the verifier discarded a finding. Mirrors core/verifier.py."""

    SOURCE_NOT_FOUND = "SOURCE_NOT_FOUND"
    EMPTY_QUOTE = "EMPTY_QUOTE"
    QUOTE_TOO_SHORT = "QUOTE_TOO_SHORT"
    QUOTE_TOO_LONG = "QUOTE_TOO_LONG"
    SPAN_NOT_GROUNDED = "SPAN_NOT_GROUNDED"
    VALUE_NOT_IN_SPAN = "VALUE_NOT_IN_SPAN"
    UNIT_MISMATCH = "UNIT_MISMATCH"
    METRIC_NOT_FOUND_NEAR_VALUE = "METRIC_NOT_FOUND_NEAR_VALUE"
    METRIC_AMBIGUOUS_IN_SPAN = "METRIC_AMBIGUOUS_IN_SPAN"
    POLARITY_CONFLICT = "POLARITY_CONFLICT"
    UNKNOWN_METRIC = "UNKNOWN_METRIC"
    DUPLICATE_FINDING = "DUPLICATE_FINDING"


class Direction(StrEnum):
    POSITIVE = "POSITIVE"
    NEGATIVE = "NEGATIVE"
    NEUTRAL = "NEUTRAL"


class Materiality(StrEnum):
    """Interpretation label. LOW means not material (rubric §4.1)."""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class FindingCategory(StrEnum):
    """Materiality categories of rubric §4.1 plus a catch-all."""

    EARNINGS = "earnings"
    GUIDANCE = "guidance"
    BALANCE_SHEET = "balance_sheet"
    CORPORATE_ACTION = "corporate_action"
    REGULATORY_LEGAL = "regulatory_legal"
    MANAGEMENT = "management"
    OPERATIONAL = "operational"
    OTHER = "other"


class DedupClass(StrEnum):
    ORIGINAL = "ORIGINAL"
    DUPLICATE = "DUPLICATE"
    SYNDICATED = "SYNDICATED"  # same event rewritten — adds no source diversity
    INDEPENDENT = "INDEPENDENT"


class Unit(StrEnum):
    PERCENT = "percent"
    BPS = "bps"
    USD = "usd"
    USD_MN = "usd_mn"
    USD_BN = "usd_bn"
    RATIO = "ratio"
    COUNT = "count"


class Comparison(StrEnum):
    YEAR_OVER_YEAR = "year_over_year"
    QUARTER_OVER_QUARTER = "quarter_over_quarter"
    VS_GUIDANCE = "vs_guidance"
    VS_PRIOR = "vs_prior"
    ABSOLUTE = "absolute"


class FiscalCalendar(StrEnum):
    CALENDAR_QUARTER = "calendar_quarter"
    WEEK_52_53 = "52_53_week"


class FilerCategory(StrEnum):
    LARGE_ACCELERATED = "large_accelerated"
    ACCELERATED = "accelerated"
    NON_ACCELERATED = "non_accelerated"


class PriceStatus(StrEnum):
    OK = "OK"
    UNAVAILABLE = "UNAVAILABLE"  # valid fetch, no data for the instrument
    STALE = "STALE"  # data exists but older than freshness_policy allows
    FETCH_FAILED = "FETCH_FAILED"  # provider/system error


class FinancialsStatus(StrEnum):
    OK = "OK"
    UNAVAILABLE = "UNAVAILABLE"  # valid fetch, expected period not on EDGAR yet
    FETCH_FAILED = "FETCH_FAILED"


class NewsStatus(StrEnum):
    OK = "OK"
    EMPTY = "EMPTY"  # successful search with zero articles — a valid input
    FETCH_FAILED = "FETCH_FAILED"


# ============================================================ patterns ====

TICKER_RE = r"^[A-Z][A-Z0-9.\-]{0,9}$"
MIC_RE = r"^[A-Z0-9]{4}$"  # ISO 10383
CIK_RE = r"^\d{10}$"  # zero-padded SEC CIK
CURRENCY_RE = r"^[A-Z]{3}$"
PERIOD_RE = r"^FY\d{4}(-Q[1-4])?$"  # FY2026-Q2 or FY2026
LABEL_RE = r"^[A-Z]{1,2}\d{1,3}$"  # citation handle: F1, N3, P1
DOCUMENT_ID_RE = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
SHA256_RE = r"^[0-9a-f]{64}$"


def content_hash(text: str) -> str:
    """Return the SHA-256 hex digest that makes a snapshot immutable."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class StrictModel(BaseModel):
    """Immutable, extra-forbidding base for every contract model."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


# Text that carries span offsets must never be altered by validation, so it
# opts out of the model-wide whitespace stripping.
CanonicalText = Annotated[
    str, StringConstraints(strip_whitespace=False, min_length=1, max_length=200_000)
]


# ========================================================== instrument ====


class InstrumentRef(StrictModel):
    """Exact identity used for resolution (rubric H1): ticker + MIC."""

    ticker: str = Field(pattern=TICKER_RE)
    mic: str = Field(pattern=MIC_RE)
    cik: str | None = Field(default=None, pattern=CIK_RE)


class Instrument(InstrumentRef):
    """One row of domain/universe.yaml (and of the instrument table)."""

    exchange: str = Field(min_length=1, max_length=64)
    company_name: str = Field(min_length=1, max_length=200)
    currency: str = Field(pattern=CURRENCY_RE)
    timezone: str
    fiscal_year_end_month: int = Field(ge=1, le=12)
    fiscal_calendar: FiscalCalendar
    sec_filer_category: FilerCategory
    sector: str | None = Field(default=None, max_length=64)
    active_from: date
    active_to: date | None = None

    @field_validator("timezone")
    @classmethod
    def _known_iana_zone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as err:
            raise ValueError(f"unknown IANA timezone: {value!r}") from err
        return value

    @model_validator(mode="after")
    def _active_window_ordered(self) -> Instrument:
        if self.active_to is not None and self.active_to < self.active_from:
            raise ValueError("active_to must not precede active_from")
        return self


# ============================================================= finding ====


class Fact(StrictModel):
    """The half of a finding that code can verify (SPEC §3 step ②).

    A numeric claim is only meaningful when fully typed: ``value`` requires
    ``metric``, ``unit`` and ``period`` (DB: ck_numeric_fact_is_typed). For
    change comparisons the sign lives in ``value`` — "declined 2%" is -2.
    """

    metric: str | None = Field(default=None, pattern=r"^[a-z][a-z0-9_]{1,63}$")
    value: float | None = None
    unit: Unit | None = None
    period: str | None = Field(default=None, pattern=PERIOD_RE)
    comparison: Comparison | None = None

    @model_validator(mode="after")
    def _numeric_fact_is_typed(self) -> Fact:
        if self.value is not None and (
            self.metric is None or self.unit is None or self.period is None
        ):
            raise ValueError("a numeric fact needs metric, unit and period")
        return self

    @property
    def is_numeric(self) -> bool:
        return self.value is not None


class Interpretation(StrictModel):
    """The half of a finding that code cannot verify; labelled as such in UI."""

    direction: Direction
    materiality: Materiality
    category: FindingCategory


class RawFinding(StrictModel):
    """Pass A output schema (guardrail G2). Untrusted until verified."""

    label: str = Field(pattern=LABEL_RE)
    document_id: str = Field(pattern=DOCUMENT_ID_RE)
    statement: str = Field(min_length=1, max_length=1000)
    claimed_quote: str = Field(max_length=2000)
    fact: Fact = Field(default_factory=Fact)
    interpretation: Interpretation


class VerifiedFinding(StrictModel):
    """An accepted finding with its span re-read from the canonical text."""

    label: str = Field(pattern=LABEL_RE)
    document_id: str = Field(pattern=DOCUMENT_ID_RE)
    statement: str = Field(min_length=1, max_length=1000)
    fact: Fact = Field(default_factory=Fact)
    interpretation: Interpretation
    source_text: str = Field(min_length=1)
    span_start: int = Field(ge=0)
    span_end: int = Field(gt=0)
    match_method: MatchMethod
    match_score: float = Field(ge=0.0, le=100.0)
    verification_status: VerificationStatus
    weight: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _consistent_acceptance(self) -> VerifiedFinding:
        if self.verification_status is VerificationStatus.REJECTED:
            raise ValueError("a verified finding cannot carry status REJECTED")
        if self.match_method is MatchMethod.NONE:
            raise ValueError("an accepted finding must have a match method")
        if (self.verification_status is VerificationStatus.STRUCTURED) != (
            self.match_method is MatchMethod.STRUCTURED
        ):
            raise ValueError("STRUCTURED status and STRUCTURED match go together")
        if self.span_end <= self.span_start:
            raise ValueError("span_end must be greater than span_start")
        if self.verification_status is VerificationStatus.NUMERIC_VERIFIED and (
            not self.fact.is_numeric
        ):
            raise ValueError("NUMERIC_VERIFIED requires a numeric fact")
        return self


class RejectedFinding(StrictModel):
    """A finding the verifier discarded, with an explainable reason."""

    label: str = Field(pattern=LABEL_RE)
    document_id: str = Field(pattern=DOCUMENT_ID_RE)
    statement: str = Field(min_length=1, max_length=1000)
    reject_reason: RejectReason
    detail: dict[str, Any] = Field(default_factory=dict)


class AnalysisOutcome(StrictModel):
    """The output contract (rubric §1), validated before it can be stored.

    Invariants: ``stance`` is present if and only if the status is
    ``SUCCEEDED``; a ``reason_code`` is present if and only if it is not; the
    reason code's own status must match; an ``override_reason`` is only valid
    on a successful run.
    """

    analysis_status: AnalysisStatus
    stance: Stance | None = None
    reason_code: ReasonCode | None = None
    override_reason: OverrideReason | None = None

    @model_validator(mode="after")
    def _contract(self) -> AnalysisOutcome:
        succeeded = self.analysis_status is AnalysisStatus.SUCCEEDED
        if succeeded != (self.stance is not None):
            raise ValueError("stance must be set exactly when status is SUCCEEDED")
        if succeeded == (self.reason_code is not None):
            raise ValueError("reason_code must be set exactly when not SUCCEEDED")
        if self.reason_code is not None and (
            self.reason_code.status is not self.analysis_status
        ):
            raise ValueError(
                f"{self.reason_code.value} belongs to status "
                f"{self.reason_code.status.value}, not {self.analysis_status.value}"
            )
        if self.override_reason is not None and not succeeded:
            raise ValueError("override_reason is only valid on a SUCCEEDED run")
        return self


# ======================================================= evidence pack ====


class PriceSnapshot(StrictModel):
    """Hard requirement H2 input. Close prices are in instrument currency."""

    status: PriceStatus
    provider: str = Field(min_length=1, max_length=64)
    session_date: date | None = None
    raw_close: float | None = Field(default=None, gt=0)
    adj_close: float | None = Field(default=None, gt=0)
    retrieved_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _ok_is_complete(self) -> PriceSnapshot:
        has_data = None not in (self.session_date, self.raw_close, self.adj_close)
        if self.status in (PriceStatus.OK, PriceStatus.STALE) and not has_data:
            raise ValueError(f"price status {self.status.value} requires close data")
        if self.status in (PriceStatus.UNAVAILABLE, PriceStatus.FETCH_FAILED) and (
            has_data
        ):
            raise ValueError(f"price status {self.status.value} must carry no data")
        return self


class FinancialsSnapshot(StrictModel):
    """Hard requirement H3 input plus the XBRL facts built by code.

    ``facts`` are STRUCTURED findings-to-be: every entry must be a fully typed
    numeric fact, and they may only exist when the expected period is
    available (the MVP ingests that single period).
    """

    status: FinancialsStatus
    provider: str = Field(min_length=1, max_length=64)
    expected_period: str = Field(pattern=PERIOD_RE)
    available_period: str | None = Field(default=None, pattern=PERIOD_RE)
    form_type: str | None = Field(default=None, max_length=8)
    accession_no: str | None = Field(default=None, pattern=r"^\d{10}-\d{2}-\d{6}$")
    period_end: date | None = None
    filed_at: date | None = None
    filing_document_id: str | None = Field(default=None, pattern=DOCUMENT_ID_RE)
    facts: list[Fact] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def _ok_is_complete(self) -> FinancialsSnapshot:
        if self.status is FinancialsStatus.OK:
            if self.available_period != self.expected_period:
                raise ValueError("status OK requires the expected period")
            if None in (self.accession_no, self.filed_at, self.filing_document_id):
                raise ValueError("status OK requires accession, filing date and doc")
        elif self.facts:
            raise ValueError("structured facts require status OK")
        for fact in self.facts:
            if not fact.is_numeric:
                raise ValueError("structured facts must be numeric")
        return self


class NewsSnapshot(StrictModel):
    """News search outcome. EMPTY is a valid input; FETCH_FAILED is not."""

    status: NewsStatus
    provider: str = Field(min_length=1, max_length=64)
    lookback_days: int = Field(ge=1, le=30)
    window_start: AwareDatetime
    window_end: AwareDatetime
    article_count: int = Field(ge=0)

    @model_validator(mode="after")
    def _counts_match_status(self) -> NewsSnapshot:
        if self.window_end <= self.window_start:
            raise ValueError("window_end must be after window_start")
        if self.status is NewsStatus.EMPTY and self.article_count != 0:
            raise ValueError("EMPTY news must have article_count 0")
        if self.status is NewsStatus.OK and self.article_count == 0:
            raise ValueError("OK news must have at least one article")
        if self.status is NewsStatus.FETCH_FAILED and self.article_count != 0:
            raise ValueError("FETCH_FAILED news must carry no articles")
        return self


class SourceDocument(StrictModel):
    """Immutable provenance record of one document in an evidence pack.

    ``canonical_text`` is the sanitised text the verifier resolves spans
    against and the UI highlights; ``content_hash`` must be its SHA-256 so a
    replay can prove the snapshot did not change. Text is untrusted data.
    """

    document_id: str = Field(pattern=DOCUMENT_ID_RE)
    label: str = Field(pattern=LABEL_RE)
    source_type: SourceType
    provider: str = Field(min_length=1, max_length=64)
    publisher: str | None = Field(default=None, max_length=200)
    canonical_url: str | None = Field(default=None, max_length=2048)
    language: str = Field(default="en", pattern=r"^[a-z]{2}(-[A-Z]{2})?$")
    title: str | None = Field(default=None, max_length=500)
    summary: str | None = Field(default=None, max_length=4000)
    published_at: AwareDatetime | None = None
    first_seen_at: AwareDatetime
    retrieved_at: AwareDatetime
    data_period: str | None = Field(default=None, pattern=PERIOD_RE)
    document_version: int = Field(default=1, ge=1)
    accession_no: str | None = Field(default=None, pattern=r"^\d{10}-\d{2}-\d{6}$")
    content_hash: str = Field(pattern=SHA256_RE)
    license_policy: str = Field(pattern=r"^[a-z][a-z0-9_]{1,63}$")
    full_text_allowed: bool
    retention_days: int | None = Field(default=None, ge=1)
    dedup_class: DedupClass = DedupClass.ORIGINAL
    dedup_group_id: str | None = Field(default=None, pattern=DOCUMENT_ID_RE)
    fetch_status: str = Field(default="OK", max_length=32)
    canonical_text: CanonicalText | None = None

    @field_validator("canonical_url")
    @classmethod
    def _https_only(cls, value: str | None) -> str | None:
        if value is not None and not value.startswith("https://"):
            raise ValueError("canonical_url must use https")
        return value

    @model_validator(mode="after")
    def _immutable_and_ordered(self) -> SourceDocument:
        if self.retrieved_at < self.first_seen_at:
            raise ValueError("retrieved_at cannot precede first_seen_at")
        if self.canonical_text is not None and (
            content_hash(self.canonical_text) != self.content_hash
        ):
            raise ValueError("content_hash does not match canonical_text")
        if self.dedup_class is not DedupClass.ORIGINAL and self.dedup_group_id is None:
            raise ValueError(f"dedup_class {self.dedup_class.value} needs a group id")
        return self


class EvidencePack(StrictModel):
    """Immutable input of one analysis run (SPEC §3 "EVIDENCE PACK").

    Replay reads this object only; nothing downstream may fetch again.
    """

    pack_version: int = Field(ge=1)
    instrument: InstrumentRef
    as_of: AwareDatetime
    market_date: date
    price: PriceSnapshot
    financials: FinancialsSnapshot
    news: NewsSnapshot
    documents: list[SourceDocument] = Field(default_factory=list, max_length=200)

    @model_validator(mode="after")
    def _documents_resolve(self) -> EvidencePack:
        ids = [d.document_id for d in self.documents]
        labels = [d.label for d in self.documents]
        if len(set(ids)) != len(ids):
            raise ValueError("document_id values must be unique within a pack")
        if len(set(labels)) != len(labels):
            raise ValueError("citation labels must be unique within a pack")
        filing_id = self.financials.filing_document_id
        if filing_id is not None:
            filing = next(
                (d for d in self.documents if d.document_id == filing_id), None
            )
            if filing is None:
                raise ValueError(f"filing document {filing_id!r} is not in the pack")
            if filing.source_type is not SourceType.REGULATORY_FILING:
                raise ValueError("the filing document must be a REGULATORY_FILING")
        for doc in self.documents:
            if doc.dedup_group_id is not None and doc.dedup_group_id not in ids:
                raise ValueError(f"dedup group {doc.dedup_group_id!r} is unknown")
        return self

    def document(self, document_id: str) -> SourceDocument:
        """Return the document with ``document_id`` or raise ``KeyError``."""
        for doc in self.documents:
            if doc.document_id == document_id:
                return doc
        raise KeyError(document_id)

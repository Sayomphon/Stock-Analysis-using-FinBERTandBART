"""fetchers/financials.py — SEC EDGAR XBRL mapper (SPEC §3 step ①, ADR 004).

Financial facts never pass through an LLM: this adapter reads the EDGAR
``companyconcept`` API, selects the facts of the latest *expected* fiscal
period (core/freshness.py, DOM-009) and renders them into the canonical
filing document that STRUCTURED findings cite (R-007).

Determinism and pinning (DATA-005/006):

* the metric map below is a fixed, reviewed subset of the design's metric
  lexicon — a wrong concept here silently corrupts the highest-weight
  findings, so it changes only with a reviewed diff and fixture audit;
* a fact must match the expected period end (exact for calendar-quarter
  filers, within the 52/53-week tolerance otherwise) and, for duration
  facts, the expected duration class — this excludes the year-to-date
  figures 10-Qs report alongside the quarter;
* among matching entries the latest ``(filed, accn)`` wins, so an
  amendment (10-Q/A, 10-K/A) supersedes the original filing, and the
  snapshot pins the accession it used.

Known coverage gap: most filers report cash-flow-statement figures only
year-to-date in 10-Qs, so ``operating_cash_flow``/``capex``/``buyback``
usually appear in Q1 and annual snapshots only. A missing metric is never
an error; a missing *period* is UNAVAILABLE and a provider/system failure
is FETCH_FAILED (D-001).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.canonical import render_structured_facts
from core.freshness import (
    FiscalPeriodSpec,
    FormKind,
    expected_financial_period,
    period_end_matches,
)
from core.models import (
    Comparison,
    Fact,
    FinancialsSnapshot,
    FinancialsStatus,
    Instrument,
    SourceDocument,
    SourceType,
    Unit,
    content_hash,
)
from core.policies import (
    FreshnessPolicy,
    LicensingMatrix,
    load_freshness_policy,
    load_licensing_matrix,
)
from fetchers.base import (
    FetchError,
    FinancialsFetchResult,
    HttpPolicy,
    HttpStatusError,
    SafeHttpClient,
    require_licence,
)

LICENCE_KEY = "sec_edgar"
EDGAR_HOST = "data.sec.gov"
FILING_LABEL = "F1"

# us-gaap concepts per metric, in fallback order: the first concept with
# facts for the expected period wins. Metric names come from the design's
# metric lexicon so verifier proximity guards recognise them (Week 4).
METRIC_CONCEPTS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        # Banks tag quarterly total net revenue with this concept and use
        # plain Revenues only in the 10-K (JPM).
        "RevenuesNetOfInterestExpense",
    ),
    "net_income": ("NetIncomeLoss",),
    "eps": ("EarningsPerShareDiluted",),
    "operating_income": ("OperatingIncomeLoss",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": ("PaymentsToAcquirePropertyPlantAndEquipment",),
    "cash": ("CashAndCashEquivalentsAtCarryingValue", "CashAndDueFromBanks"),
    "dividend": ("CommonStockDividendsPerShareDeclared",),
    "buyback": ("PaymentsForRepurchaseOfCommonStock",),
}

# Balance-sheet metrics are instant facts (no duration); everything else
# must match the expected duration class below.
INSTANT_METRICS = frozenset({"cash"})
# Reported in XBRL unit "USD/shares"; stored as usd with the per-share
# meaning carried by the metric itself (the Unit vocabulary has no
# per-share member — extending it is a versioned contract change).
PER_SHARE_METRICS = frozenset({"eps", "dividend"})

_QUARTER_DURATION_DAYS = (80, 100)  # 13/14-week quarters inclusive
_ANNUAL_DURATION_DAYS = (350, 380)  # 52/53-week years inclusive
_ACCESSION_RE = r"^\d{10}-\d{2}-\d{6}$"


class _ConceptEntry(BaseModel):
    """One reported fact row of an EDGAR companyconcept response."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    start: date | None = None
    end: date
    val: float
    accn: str = Field(pattern=_ACCESSION_RE)
    form: str = Field(max_length=8)
    filed: date


def _now_utc() -> datetime:
    return datetime.now(UTC)


class EdgarXbrlFetcher:
    """FinancialFetcher over the SEC EDGAR companyconcept API.

    SEC fair access is enforced from the licence policy: the mandatory
    ``User-Agent`` (with contact information) and the request-rate cap
    become client-side settings. ``transport`` and ``clock`` are
    injectable for offline contract tests.
    """

    def __init__(
        self,
        *,
        user_agent: str,
        environment: str = "development",
        licensing: LicensingMatrix | None = None,
        freshness: FreshnessPolicy | None = None,
        clock: Callable[[], datetime] = _now_utc,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        licensing = licensing if licensing is not None else load_licensing_matrix()
        self._licence = require_licence(licensing, LICENCE_KEY, environment)
        access = self._licence.access_policy or {}
        if access.get("user_agent_required") and not user_agent.strip():
            raise ValueError("SEC fair access requires a User-Agent with contact")
        max_rps = access.get("max_requests_per_second")
        interval = 1.0 / float(max_rps) if max_rps else 0.0
        self._freshness = (
            freshness if freshness is not None else load_freshness_policy()
        )
        self._clock = clock
        self._http = SafeHttpClient(
            HttpPolicy(
                allowed_hosts=frozenset({EDGAR_HOST}),
                min_request_interval_seconds=interval,
            ),
            default_headers={"User-Agent": user_agent.strip()},
            transport=transport,
            sleep=sleep,
        )

    def close(self) -> None:
        self._http.close()

    def fetch(
        self, instrument: Instrument, *, as_of: datetime
    ) -> FinancialsFetchResult:
        """Facts of the latest expected period, or a typed non-OK snapshot."""
        as_of_date = as_of.astimezone(ZoneInfo(self._freshness.timezone)).date()
        spec = expected_financial_period(instrument, as_of_date, self._freshness)
        if instrument.cik is None:
            # The universe guarantees a CIK; losing it is a system defect,
            # never evidence about the company (D-001).
            return _failed(spec)
        try:
            selected = self._select_facts(instrument, spec)
        except FetchError:
            return _failed(spec)
        if not selected:
            return FinancialsFetchResult(
                snapshot=FinancialsSnapshot(
                    status=FinancialsStatus.UNAVAILABLE,
                    provider=LICENCE_KEY,
                    expected_period=spec.label,
                )
            )
        return self._ok_result(instrument, spec, selected)

    # ------------------------------------------------------- selection --

    def _select_facts(
        self, instrument: Instrument, spec: FiscalPeriodSpec
    ) -> dict[str, _ConceptEntry]:
        """Best matching entry per metric; empty when the period is absent."""
        selected: dict[str, _ConceptEntry] = {}
        for metric, concepts in METRIC_CONCEPTS.items():
            unit_key = "USD/shares" if metric in PER_SHARE_METRICS else "USD"
            for concept in concepts:
                entries = self._concept_entries(instrument, concept, unit_key)
                matching = [
                    e
                    for e in entries
                    if self._entry_matches(e, metric, instrument, spec)
                ]
                if matching:
                    selected[metric] = max(matching, key=lambda e: (e.filed, e.accn))
                    break
        return selected

    def _concept_entries(
        self, instrument: Instrument, concept: str, unit_key: str
    ) -> list[_ConceptEntry]:
        """Fact rows of one concept in the metric's unit; [] when absent."""
        url = (
            f"https://{EDGAR_HOST}/api/xbrl/companyconcept/"
            f"CIK{instrument.cik}/us-gaap/{concept}.json"
        )
        try:
            payload = self._http.get_json(url)
        except HttpStatusError as err:
            if err.status_code == 404:
                return []  # the registrant never reported this concept
            raise
        units = payload.get("units") if isinstance(payload, dict) else None
        if not isinstance(units, dict):
            raise HttpStatusError("malformed companyconcept payload")
        rows = units.get(unit_key)
        if not isinstance(rows, list):
            return []
        entries: list[_ConceptEntry] = []
        for row in rows:
            try:
                entries.append(_ConceptEntry.model_validate(row))
            except ValidationError:
                continue  # tolerate a malformed row, never a malformed body
        return entries

    def _entry_matches(
        self,
        entry: _ConceptEntry,
        metric: str,
        instrument: Instrument,
        spec: FiscalPeriodSpec,
    ) -> bool:
        if entry.form not in self._freshness.financials.accepted_forms:
            return False
        if not period_end_matches(spec, entry.end, instrument, self._freshness):
            return False
        if metric in INSTANT_METRICS:
            return entry.start is None
        if entry.start is None:
            return False
        duration = (entry.end - entry.start).days + 1
        low, high = (
            _ANNUAL_DURATION_DAYS
            if spec.form_kind is FormKind.ANNUAL
            else _QUARTER_DURATION_DAYS
        )
        return low <= duration <= high

    # -------------------------------------------------------- assembly --

    def _ok_result(
        self,
        instrument: Instrument,
        spec: FiscalPeriodSpec,
        selected: dict[str, _ConceptEntry],
    ) -> FinancialsFetchResult:
        operative = _operative_entry(spec, selected.values())
        facts = [
            Fact(
                metric=metric,
                value=entry.val,
                unit=Unit.USD,
                period=spec.label,
                comparison=Comparison.ABSOLUTE,
            )
            for metric, entry in sorted(selected.items())
        ]
        canonical_text = render_structured_facts(facts)
        retrieved_at = self._clock()
        document_id = f"sec:{operative.accn}"
        filing = SourceDocument(
            document_id=document_id,
            label=FILING_LABEL,
            source_type=SourceType.REGULATORY_FILING,
            provider=LICENCE_KEY,
            publisher=instrument.company_name,
            canonical_url=archives_url(instrument, operative.accn),
            title=f"{instrument.company_name} {operative.form} ({spec.label})",
            # EDGAR reports the filing date without a time, so published_at
            # stays unset; recency weighting for financial statements uses
            # the data period, not the document age (source_policy).
            first_seen_at=retrieved_at,
            retrieved_at=retrieved_at,
            data_period=spec.label,
            accession_no=operative.accn,
            content_hash=content_hash(canonical_text),
            license_policy=LICENCE_KEY,
            full_text_allowed=self._licence.full_text_allowed,
            retention_days=self._licence.retention_days,
            canonical_text=canonical_text,
        )
        snapshot = FinancialsSnapshot(
            status=FinancialsStatus.OK,
            provider=LICENCE_KEY,
            expected_period=spec.label,
            available_period=spec.label,
            form_type=operative.form,
            accession_no=operative.accn,
            period_end=operative.end,
            filed_at=operative.filed,
            filing_document_id=document_id,
            facts=facts,
        )
        return FinancialsFetchResult(snapshot=snapshot, filing=filing)


def _operative_entry(
    spec: FiscalPeriodSpec, entries: Iterable[_ConceptEntry]
) -> _ConceptEntry:
    """The filing the snapshot pins: latest ``(filed, accn)`` among the
    selected entries whose form matches the period kind (10-Q(/A) for a
    quarter, 10-K(/A) for a fiscal year), so an amendment supersedes the
    original. Some facts of a quarter are re-tagged by a later 10-K (for
    example quarterly dividends declared); those must not steal the pin,
    but they do serve as the fallback when nothing else matched.
    """
    expected_base = "10-K" if spec.form_kind is FormKind.ANNUAL else "10-Q"
    matching = [e for e in entries if e.form.split("/")[0] == expected_base]
    return max(matching or entries, key=lambda e: (e.filed, e.accn))


def _failed(spec: FiscalPeriodSpec) -> FinancialsFetchResult:
    return FinancialsFetchResult(
        snapshot=FinancialsSnapshot(
            status=FinancialsStatus.FETCH_FAILED,
            provider=LICENCE_KEY,
            expected_period=spec.label,
        )
    )


def archives_url(instrument: Instrument, accession: str) -> str:
    """Stable EDGAR archive folder of one filing (owner-auditable)."""
    cik_number = int(instrument.cik or 0)
    return (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{cik_number}/{accession.replace('-', '')}/"
    )

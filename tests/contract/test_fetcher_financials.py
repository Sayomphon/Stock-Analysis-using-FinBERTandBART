"""Contract tests for fetchers/financials.py — the EDGAR XBRL mapper.

The exit-gate suite replays the mapper over the recorded EDGAR fixtures
(tests/fixtures/edgar, public domain) and asserts the exact values pinned
in ``expected_facts.yaml`` — the table a human audits against the real
filings (AUDIT.md). Everything runs offline (DATA-013). Synthetic
transports cover amendment pinning, YTD exclusion and failure typing.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from core.canonical import render_structured_facts
from core.models import (
    FinancialsStatus,
    Instrument,
    SourceType,
    content_hash,
)
from core.policies import Universe, load_universe
from fetchers.financials import EdgarXbrlFetcher

FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "edgar"

EXPECTED = yaml.safe_load(
    (FIXTURE_DIR / "expected_facts.yaml").read_text(encoding="utf-8")
)
AS_OF = datetime.fromisoformat(EXPECTED["as_of"])
MVP_TICKERS = sorted(EXPECTED["instruments"])


def no_sleep(seconds: float) -> None:
    """The SEC rate limiter may ask to pause; tests never actually wait."""


@pytest.fixture(scope="module")
def universe() -> Universe:
    return load_universe()


def instrument(universe: Universe, ticker: str) -> Instrument:
    for inst in universe.instruments:
        if inst.ticker == ticker:
            return inst
    raise AssertionError(f"{ticker} not in universe")


def fixture_transport() -> httpx.MockTransport:
    """Serve the recorded fixtures exactly like the companyconcept API."""

    def handler(request: httpx.Request) -> httpx.Response:
        parts = request.url.path.removesuffix(".json").split("/")
        cik, concept = parts[-3].removeprefix("CIK"), parts[-1]
        for ticker_dir in sorted(FIXTURE_DIR.iterdir()):
            path = ticker_dir / f"{concept}.json"
            if not path.is_file():
                continue
            if json.loads(path.read_text(encoding="utf-8"))["cik"] == int(cik):
                return httpx.Response(
                    200,
                    content=path.read_bytes(),
                    headers={"content-type": "application/json"},
                )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def fetcher_for(
    transport: httpx.BaseTransport, clock: datetime | None = None
) -> EdgarXbrlFetcher:
    kwargs: dict[str, Any] = {}
    if clock is not None:
        kwargs["clock"] = lambda: clock
    return EdgarXbrlFetcher(
        user_agent="tests (offline)",
        transport=transport,
        sleep=no_sleep,
        **kwargs,
    )


# ============================================== exit gate (DATA-005) ======


class TestRecordedFixturesMatchAuditedExpectations:
    """Week 3 exit gate: mapped metrics equal the audited values, 10/10."""

    @pytest.mark.parametrize("ticker", MVP_TICKERS)
    def test_snapshot_matches_the_pinned_expectation(
        self, universe: Universe, ticker: str
    ) -> None:
        expected = EXPECTED["instruments"][ticker]
        fetcher = fetcher_for(fixture_transport())
        result = fetcher.fetch(instrument(universe, ticker), as_of=AS_OF)
        fetcher.close()
        snapshot = result.snapshot
        assert snapshot.status is FinancialsStatus.OK
        assert snapshot.expected_period == expected["expected_period"]
        assert snapshot.available_period == expected["expected_period"]
        assert snapshot.accession_no == expected["accession_no"]
        assert snapshot.form_type == expected["form_type"]
        assert snapshot.period_end == expected["period_end"]
        assert snapshot.filed_at == expected["filed_at"]
        assert {fact.metric: fact.value for fact in snapshot.facts} == expected["facts"]

    def test_every_instrument_reports_the_research_floor(self) -> None:
        # Coverage guard: net income and diluted EPS are mapped for all 10
        # instruments; revenue for every non-bank plus JPM via the bank
        # concept fallback.
        for ticker in MVP_TICKERS:
            facts = EXPECTED["instruments"][ticker]["facts"]
            assert {"net_income", "eps", "revenue"} <= set(facts), ticker

    @pytest.mark.parametrize("ticker", MVP_TICKERS)
    def test_filing_document_is_canonical_and_licence_clean(
        self, universe: Universe, ticker: str
    ) -> None:
        retrieved = datetime(2026, 8, 24, 21, 30, tzinfo=UTC)
        fetcher = fetcher_for(fixture_transport(), clock=retrieved)
        result = fetcher.fetch(instrument(universe, ticker), as_of=AS_OF)
        fetcher.close()
        filing = result.filing
        assert filing is not None
        snapshot = result.snapshot
        assert filing.document_id == f"sec:{snapshot.accession_no}"
        assert filing.document_id == snapshot.filing_document_id
        assert filing.source_type is SourceType.REGULATORY_FILING
        assert filing.license_policy == "sec_edgar"
        assert filing.full_text_allowed
        assert filing.data_period == snapshot.expected_period
        assert filing.retrieved_at == retrieved
        assert filing.canonical_url is not None
        assert filing.canonical_url.startswith("https://www.sec.gov/Archives/")
        assert filing.canonical_text == render_structured_facts(snapshot.facts)
        assert filing.content_hash == content_hash(filing.canonical_text or "")


# ==================================================== synthetic cases =====


def concept_payload(cik: str, concept: str, rows: list[dict[str, Any]]) -> bytes:
    return json.dumps(
        {
            "cik": int(cik),
            "taxonomy": "us-gaap",
            "tag": concept,
            "units": {"USD": rows},
        }
    ).encode()


def synthetic_transport(
    responses: dict[str, list[dict[str, Any]] | int],
) -> httpx.MockTransport:
    """Map concept name -> USD rows (or an HTTP status for errors)."""

    def handler(request: httpx.Request) -> httpx.Response:
        concept = request.url.path.removesuffix(".json").split("/")[-1]
        value = responses.get(concept, 404)
        if isinstance(value, int):
            return httpx.Response(value)
        return httpx.Response(
            200,
            content=concept_payload("0000019617", concept, value),
            headers={"content-type": "application/json"},
        )

    return httpx.MockTransport(handler)


def jpm_row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "start": "2026-04-01",
        "end": "2026-06-30",
        "val": 21_155_000_000,
        "accn": "0001628280-26-054343",
        "fy": 2026,
        "fp": "Q2",
        "form": "10-Q",
        "filed": "2026-08-06",
    }
    row.update(overrides)
    return row


class TestSelectionRules:
    def test_an_amendment_supersedes_the_original_filing(
        self, universe: Universe
    ) -> None:
        # DATA-006: the 10-Q/A restates net income; its value and accession
        # must win over the original 10-Q.
        amended = jpm_row(
            val=20_900_000_000,
            accn="0001628280-26-060000",
            form="10-Q/A",
            filed="2026-08-20",
        )
        transport = synthetic_transport({"NetIncomeLoss": [jpm_row(), amended]})
        fetcher = fetcher_for(transport)
        result = fetcher.fetch(instrument(universe, "JPM"), as_of=AS_OF)
        fetcher.close()
        snapshot = result.snapshot
        assert snapshot.status is FinancialsStatus.OK
        assert snapshot.accession_no == "0001628280-26-060000"
        assert snapshot.form_type == "10-Q/A"
        assert [fact.value for fact in snapshot.facts] == [20_900_000_000]

    def test_year_to_date_durations_are_excluded(self, universe: Universe) -> None:
        # A 10-Q reports the half-year alongside the quarter; only the
        # quarter duration may match a quarterly period.
        ytd = jpm_row(start="2026-01-01", val=43_000_000_000)
        transport = synthetic_transport({"NetIncomeLoss": [ytd]})
        fetcher = fetcher_for(transport)
        result = fetcher.fetch(instrument(universe, "JPM"), as_of=AS_OF)
        fetcher.close()
        assert result.snapshot.status is FinancialsStatus.UNAVAILABLE

    def test_other_periods_and_unaccepted_forms_are_excluded(
        self, universe: Universe
    ) -> None:
        wrong_period = jpm_row(start="2025-04-01", end="2025-06-30")
        press_release = jpm_row(form="8-K")
        transport = synthetic_transport(
            {"NetIncomeLoss": [wrong_period, press_release]}
        )
        fetcher = fetcher_for(transport)
        result = fetcher.fetch(instrument(universe, "JPM"), as_of=AS_OF)
        fetcher.close()
        assert result.snapshot.status is FinancialsStatus.UNAVAILABLE
        assert result.filing is None

    def test_malformed_rows_are_tolerated_beside_good_ones(
        self, universe: Universe
    ) -> None:
        transport = synthetic_transport(
            {"NetIncomeLoss": [{"garbage": True}, jpm_row()]}
        )
        fetcher = fetcher_for(transport)
        result = fetcher.fetch(instrument(universe, "JPM"), as_of=AS_OF)
        fetcher.close()
        assert result.snapshot.status is FinancialsStatus.OK


class TestSelectionEdgeCases:
    def test_a_duration_metric_without_a_start_date_is_excluded(
        self, universe: Universe
    ) -> None:
        instant_shaped = jpm_row()
        del instant_shaped["start"]
        transport = synthetic_transport({"NetIncomeLoss": [instant_shaped]})
        fetcher = fetcher_for(transport)
        result = fetcher.fetch(instrument(universe, "JPM"), as_of=AS_OF)
        fetcher.close()
        assert result.snapshot.status is FinancialsStatus.UNAVAILABLE

    def test_an_instant_metric_with_a_duration_is_excluded(
        self, universe: Universe
    ) -> None:
        # `cash` is a balance-sheet fact; a duration row cannot serve it.
        transport = synthetic_transport({"CashAndDueFromBanks": [jpm_row()]})
        fetcher = fetcher_for(transport)
        result = fetcher.fetch(instrument(universe, "JPM"), as_of=AS_OF)
        fetcher.close()
        assert result.snapshot.status is FinancialsStatus.UNAVAILABLE

    def test_a_units_table_with_the_wrong_shape_is_treated_as_absent(
        self, universe: Universe
    ) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=json.dumps({"cik": 19617, "units": {"USD": "junk"}}).encode(),
                headers={"content-type": "application/json"},
            )

        fetcher = fetcher_for(httpx.MockTransport(handler))
        result = fetcher.fetch(instrument(universe, "JPM"), as_of=AS_OF)
        fetcher.close()
        assert result.snapshot.status is FinancialsStatus.UNAVAILABLE


class TestFailureTyping:
    def test_a_missing_cik_is_a_system_failure(self, universe: Universe) -> None:
        broken = instrument(universe, "JPM").model_copy(update={"cik": None})
        fetcher = fetcher_for(fixture_transport())
        result = fetcher.fetch(broken, as_of=AS_OF)
        fetcher.close()
        assert result.snapshot.status is FinancialsStatus.FETCH_FAILED

    def test_a_malformed_payload_body_is_fetch_failed(self, universe: Universe) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=json.dumps({"no": "units"}).encode(),
                headers={"content-type": "application/json"},
            )

        fetcher = fetcher_for(httpx.MockTransport(handler))
        result = fetcher.fetch(instrument(universe, "JPM"), as_of=AS_OF)
        fetcher.close()
        assert result.snapshot.status is FinancialsStatus.FETCH_FAILED

    def test_absent_concepts_mean_unavailable_not_failed(
        self, universe: Universe
    ) -> None:
        fetcher = fetcher_for(synthetic_transport({}))
        result = fetcher.fetch(instrument(universe, "JPM"), as_of=AS_OF)
        fetcher.close()
        assert result.snapshot.status is FinancialsStatus.UNAVAILABLE

    def test_server_errors_are_fetch_failed(self, universe: Universe) -> None:
        fetcher = fetcher_for(synthetic_transport({"NetIncomeLoss": 500}))
        result = fetcher.fetch(instrument(universe, "JPM"), as_of=AS_OF)
        fetcher.close()
        snapshot = result.snapshot
        assert snapshot.status is FinancialsStatus.FETCH_FAILED
        assert snapshot.facts == []

    def test_network_failures_are_fetch_failed(self, universe: Universe) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("boom", request=request)

        fetcher = fetcher_for(httpx.MockTransport(handler))
        result = fetcher.fetch(instrument(universe, "JPM"), as_of=AS_OF)
        fetcher.close()
        assert result.snapshot.status is FinancialsStatus.FETCH_FAILED

    def test_a_blank_user_agent_is_refused(self) -> None:
        with pytest.raises(ValueError, match="User-Agent"):
            EdgarXbrlFetcher(user_agent="   ")


class TestNoLlmInvolvement:
    def test_fetchers_never_import_the_llm_layer(self) -> None:
        # ADR 004: financial facts are built by code; the fetchers package
        # must have no path to an LLM client.
        fetchers_dir = Path(__file__).resolve().parents[2] / "fetchers"
        for module in fetchers_dir.glob("*.py"):
            source = module.read_text(encoding="utf-8")
            assert "import llm" not in source, module.name
            assert "from llm" not in source, module.name

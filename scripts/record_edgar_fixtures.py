"""scripts/record_edgar_fixtures.py — record trimmed EDGAR XBRL fixtures.

Developer tool with network access (never run in CI): downloads each MVP
instrument's ``companyfacts`` once (SEC fair access: mandatory User-Agent,
spaced requests), then writes ``companyconcept``-shaped fixture files for
exactly the concepts ``fetchers/financials.py`` maps, trimmed to recent
accepted filings. It then replays the real fetcher offline over those
fixtures and writes:

* ``tests/fixtures/edgar/expected_facts.yaml`` — the pinned mapper output
  the exit-gate contract test asserts against (DATA-005, DATA-013);
* ``tests/fixtures/edgar/AUDIT.md`` — the table a human checks against the
  actual filings (Week 3 exit gate: metrics correct 10/10).

Usage
-----
    SEC_EDGAR_USER_AGENT="name (contact@email)" \
        python scripts/record_edgar_fixtures.py [--as-of 2026-08-24]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import httpx  # noqa: E402
import yaml  # noqa: E402

from core.canonical import format_number  # noqa: E402
from core.policies import load_freshness_policy, load_universe  # noqa: E402
from fetchers.base import HttpPolicy, SafeHttpClient  # noqa: E402
from fetchers.financials import (  # noqa: E402
    EDGAR_HOST,
    METRIC_CONCEPTS,
    EdgarXbrlFetcher,
    archives_url,
)

FIXTURE_DIR = REPO / "tests" / "fixtures" / "edgar"
# Keep roughly the last five quarters of entries: enough for the expected
# period, its amendments and the annual/quarterly duration variants.
TRIM_WINDOW_DAYS = 550
COMPANYFACTS_MAX_BYTES = 60_000_000


def record_instrument_fixtures(
    client: SafeHttpClient, ticker: str, cik: str, cutoff: date
) -> list[str]:
    """Write one fixture file per mapped concept; returns the concepts kept."""
    payload = client.get_json(
        f"https://{EDGAR_HOST}/api/xbrl/companyfacts/CIK{cik}.json"
    )
    gaap = payload.get("facts", {}).get("us-gaap", {})
    accepted_forms = set(load_freshness_policy().financials.accepted_forms)
    out_dir = FIXTURE_DIR / ticker
    out_dir.mkdir(parents=True, exist_ok=True)
    kept: list[str] = []
    for concepts in METRIC_CONCEPTS.values():
        for concept in concepts:
            path = out_dir / f"{concept}.json"
            units = _trimmed_units(gaap.get(concept), accepted_forms, cutoff)
            if not units:
                path.unlink(missing_ok=True)  # absent concept -> 404 in tests
                continue
            fixture = {
                "cik": int(cik),
                "taxonomy": "us-gaap",
                "tag": concept,
                "entityName": payload.get("entityName", ""),
                "units": units,
            }
            path.write_text(
                json.dumps(fixture, indent=1, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            kept.append(concept)
    return kept


def _trimmed_units(
    concept_payload: Any, accepted_forms: set[str], cutoff: date
) -> dict[str, list[dict[str, Any]]]:
    if not isinstance(concept_payload, dict):
        return {}
    units: dict[str, list[dict[str, Any]]] = {}
    for unit_key, rows in concept_payload.get("units", {}).items():
        if unit_key not in ("USD", "USD/shares") or not isinstance(rows, list):
            continue
        recent = [row for row in rows if _is_recent(row, accepted_forms, cutoff)]
        if recent:
            units[unit_key] = recent
    return units


def _is_recent(row: Any, accepted_forms: set[str], cutoff: date) -> bool:
    if not isinstance(row, dict) or row.get("form") not in accepted_forms:
        return False
    try:
        return date.fromisoformat(row["end"]) >= cutoff
    except (KeyError, TypeError, ValueError):
        return False


def fixture_transport() -> httpx.MockTransport:
    """Serve the recorded fixtures exactly like the companyconcept API."""

    def handler(request: httpx.Request) -> httpx.Response:
        # /api/xbrl/companyconcept/CIK##########/us-gaap/<Concept>.json
        parts = request.url.path.removesuffix(".json").split("/")
        cik, concept = parts[-3].removeprefix("CIK"), parts[-1]
        for ticker_dir in FIXTURE_DIR.iterdir():
            path = ticker_dir / f"{concept}.json"
            if not path.is_file():
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload["cik"] == int(cik):
                return httpx.Response(
                    200,
                    content=path.read_bytes(),
                    headers={"content-type": "application/json"},
                )
        return httpx.Response(404)

    return httpx.MockTransport(handler)


def replay_and_write_expectations(as_of: datetime, user_agent: str) -> None:
    """Run the real mapper offline over the fixtures; write yaml + audit."""
    universe = load_universe()
    fetcher = EdgarXbrlFetcher(user_agent=user_agent, transport=fixture_transport())
    expectations: dict[str, Any] = {}
    audit_rows: list[str] = []
    for instrument in universe.instruments:
        result = fetcher.fetch(instrument, as_of=as_of)
        snapshot = result.snapshot
        expectations[instrument.ticker] = {
            "status": snapshot.status.value,
            "expected_period": snapshot.expected_period,
            "accession_no": snapshot.accession_no,
            "form_type": snapshot.form_type,
            "period_end": snapshot.period_end,
            "filed_at": snapshot.filed_at,
            "facts": {
                fact.metric: fact.value
                for fact in snapshot.facts
                if fact.metric is not None
            },
        }
        url = (
            archives_url(instrument, snapshot.accession_no)
            if snapshot.accession_no
            else ""
        )
        for fact in snapshot.facts:
            audit_rows.append(
                f"| {instrument.ticker} | {snapshot.expected_period} "
                f"| {fact.metric} | {format_number(fact.value)} "
                f"| {snapshot.form_type} "
                f"| [{snapshot.accession_no}]({url}) | [ ] |"
            )
        if not snapshot.facts:
            audit_rows.append(
                f"| {instrument.ticker} | {snapshot.expected_period} | — "
                f"| {snapshot.status.value} | — | — | [ ] |"
            )
    fetcher.close()

    document = {
        "as_of": as_of.isoformat(),
        "recorded_on": as_of.date(),
        "source": "SEC EDGAR companyfacts API (public domain)",
        "instruments": expectations,
    }
    (FIXTURE_DIR / "expected_facts.yaml").write_text(
        "# Generated by scripts/record_edgar_fixtures.py — do not edit by\n"
        "# hand; re-record instead. Owner audit: see AUDIT.md.\n"
        + yaml.safe_dump(document, sort_keys=True),
        encoding="utf-8",
    )
    (FIXTURE_DIR / "AUDIT.md").write_text(
        "# EDGAR fixture audit — Week 3 exit gate\n\n"
        f"Recorded {as_of.date()} from SEC EDGAR (public domain). For each\n"
        "row, open the filing (accession link) and confirm the mapped value\n"
        "against the statement for the stated period, then tick the box.\n"
        "The exit gate needs all 10 instruments verified. If a mapped value\n"
        "is not the headline figure (for example a revenue subtotal), fix\n"
        "the concept order in `fetchers/financials.py::METRIC_CONCEPTS`,\n"
        "re-record and re-audit.\n\n"
        "| Ticker | Period | Metric | Value | Form | Accession | Verified |\n"
        "|---|---|---|---|---|---|---|\n" + "\n".join(audit_rows) + "\n",
        encoding="utf-8",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--as-of",
        type=date.fromisoformat,
        default=datetime.now(UTC).date(),
        help="pin the analysis date recorded into expected_facts.yaml",
    )
    args = parser.parse_args(argv)

    user_agent = os.environ.get("SEC_EDGAR_USER_AGENT", "").strip()
    if not user_agent:
        print("set SEC_EDGAR_USER_AGENT='name (contact@email)'", file=sys.stderr)
        return 2

    # Pin to the market close so the recorded as_of is a completed session.
    as_of = datetime.combine(args.as_of, time(21, 0), tzinfo=UTC)
    cutoff = args.as_of - timedelta(days=TRIM_WINDOW_DAYS)
    universe = load_universe()
    client = SafeHttpClient(
        HttpPolicy(
            allowed_hosts=frozenset({EDGAR_HOST}),
            max_body_bytes=COMPANYFACTS_MAX_BYTES,
            min_request_interval_seconds=0.5,
        ),
        default_headers={"User-Agent": user_agent},
    )
    try:
        for instrument in universe.instruments:
            if instrument.cik is None:
                print(f"{instrument.ticker}: no CIK, skipped", file=sys.stderr)
                continue
            kept = record_instrument_fixtures(
                client, instrument.ticker, instrument.cik, cutoff
            )
            print(f"{instrument.ticker}: {len(kept)} concept fixtures")
    finally:
        client.close()

    replay_and_write_expectations(as_of, user_agent)
    print(f"wrote {FIXTURE_DIR / 'expected_facts.yaml'} and AUDIT.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

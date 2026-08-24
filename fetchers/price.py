"""fetchers/price.py — daily close prices behind the PriceFetcher interface.

The MVP development provider is yfinance (D-003: development only — the
licence gate refuses every other environment, which is exactly how
DATA-012 keeps it off any production path; the licensed production
adapter replaces it in Week 8). The provider library stays behind a
``PriceBarDownloader`` so contract tests inject plain bars and the heavy
dependency is imported only when actually used.

The snapshot keeps raw and adjusted close apart (DATA-003): raw is what
the market printed, adjusted restates history for splits/dividends. The
freshness verdict comes from core/freshness.py — bars newer than the
latest completed session (intraday leaks) are dropped, never analysed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Protocol

from core.freshness import latest_completed_session, price_status
from core.models import Instrument, PriceSnapshot, PriceStatus
from core.policies import (
    FreshnessPolicy,
    LicensingMatrix,
    load_freshness_policy,
    load_licensing_matrix,
)
from fetchers.base import require_licence

LICENCE_KEY = "yfinance"
# Enough calendar days to always contain a completed session, holidays and
# provider gaps included.
DEFAULT_LOOKBACK_DAYS = 14


@dataclass(frozen=True)
class PriceBar:
    """One daily bar: the raw close and the split/dividend-adjusted close."""

    session_date: date
    raw_close: float
    adj_close: float


class PriceBarDownloader(Protocol):
    """Returns recent daily bars for one symbol, oldest or newest first."""

    def __call__(self, symbol: str, *, lookback_days: int) -> Sequence[PriceBar]: ...


def _now_utc() -> datetime:
    return datetime.now(UTC)


class YFinancePriceFetcher:
    """PriceFetcher over daily Yahoo Finance data (development only).

    ``downloader`` defaults to the real yfinance download; inject a fake
    for tests. Provider exceptions and malformed bars become FETCH_FAILED
    snapshots — never INSUFFICIENT and never an exception to the caller
    (D-001).
    """

    def __init__(
        self,
        *,
        environment: str = "development",
        licensing: LicensingMatrix | None = None,
        freshness: FreshnessPolicy | None = None,
        downloader: PriceBarDownloader | None = None,
        clock: Callable[[], datetime] = _now_utc,
    ) -> None:
        licensing = licensing if licensing is not None else load_licensing_matrix()
        require_licence(licensing, LICENCE_KEY, environment)
        self._freshness = (
            freshness if freshness is not None else load_freshness_policy()
        )
        self._downloader = (
            downloader if downloader is not None else yfinance_downloader()
        )
        self._clock = clock

    def fetch(self, instrument: Instrument, *, as_of: datetime) -> PriceSnapshot:
        """The close of the most recent completed session, with freshness."""
        retrieved_at = self._clock()
        try:
            bars = list(
                self._downloader(instrument.ticker, lookback_days=DEFAULT_LOOKBACK_DAYS)
            )
        except Exception:  # provider libraries raise anything; fail closed
            return PriceSnapshot(
                status=PriceStatus.FETCH_FAILED,
                provider=LICENCE_KEY,
                retrieved_at=retrieved_at,
            )
        if any(not _is_valid_bar(bar) for bar in bars):
            # Malformed provider output is a system failure, not evidence.
            return PriceSnapshot(
                status=PriceStatus.FETCH_FAILED,
                provider=LICENCE_KEY,
                retrieved_at=retrieved_at,
            )
        latest_session = latest_completed_session(as_of, self._freshness)
        completed = [bar for bar in bars if bar.session_date <= latest_session]
        if not completed:
            return PriceSnapshot(
                status=PriceStatus.UNAVAILABLE,
                provider=LICENCE_KEY,
                retrieved_at=retrieved_at,
            )
        latest = max(completed, key=lambda bar: bar.session_date)
        return PriceSnapshot(
            status=price_status(latest.session_date, as_of, self._freshness),
            provider=LICENCE_KEY,
            session_date=latest.session_date,
            raw_close=latest.raw_close,
            adj_close=latest.adj_close,
            retrieved_at=retrieved_at,
        )


def _is_valid_bar(bar: PriceBar) -> bool:
    return (
        math.isfinite(bar.raw_close)
        and math.isfinite(bar.adj_close)
        and bar.raw_close > 0
        and bar.adj_close > 0
    )


def yfinance_downloader() -> PriceBarDownloader:
    """The real downloader; imports yfinance only when first called.

    Ports V1 ``src/apis.py`` normalisation: single-ticker MultiIndex
    flattening, ``auto_adjust=False`` so Close and Adj Close stay separate,
    and silent dropping of rows without both closes. Raises when the
    provider answers with a multi-ticker frame or without the expected
    columns; the fetcher maps every raise to FETCH_FAILED.
    """

    def download(symbol: str, *, lookback_days: int) -> Sequence[PriceBar]:
        import yfinance as yf

        frame = yf.download(
            tickers=symbol,
            period=f"{lookback_days}d",
            interval="1d",
            auto_adjust=False,
            actions=False,
            progress=False,
            threads=False,
        )
        if frame is None or frame.empty:
            return []
        if hasattr(frame.columns, "levels"):  # MultiIndex even for one ticker
            if len(frame.columns.get_level_values(-1).unique()) > 1:
                raise ValueError(f"multiple tickers returned for {symbol!r}")
            frame.columns = frame.columns.get_level_values(0)
        frame.columns = [
            str(column).strip().lower().replace(" ", "_") for column in frame.columns
        ]
        if "close" not in frame.columns or "adj_close" not in frame.columns:
            raise ValueError(f"missing close columns for {symbol!r}")
        bars = []
        for index, row in frame.iterrows():
            raw, adj = row["close"], row["adj_close"]
            if raw is None or adj is None or math.isnan(raw) or math.isnan(adj):
                continue
            bars.append(
                PriceBar(
                    session_date=index.date(),
                    raw_close=float(raw),
                    adj_close=float(adj),
                )
            )
        return bars

    return download

"""Stage 1 — market-price and news data wrappers.

Price history is downloaded from Yahoo Finance through ``yfinance``; no price
API key is required. News continues to use NewsAPI.

Public functions
----------------
* :func:`get_stock_data`  — intraday OHLCV for live price/chart features.
* :func:`get_daily_data`  — daily OHLCV for indicators and backtesting.
* :func:`get_latest_news` — NewsAPI ``/everything`` endpoint.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests

from config import settings


_YFINANCE_INTERVAL_ALIASES = {
    "1min": "1m",
    "5min": "5m",
    "15min": "15m",
    "30min": "30m",
    "60min": "60m",
}
_OHLCV_COLUMNS = ("open", "high", "low", "close", "volume")


def _download_yfinance(
    symbol: str,
    *,
    period: str,
    interval: str,
) -> pd.DataFrame:
    """Download one symbol while keeping the optional dependency isolated."""
    try:
        import yfinance as yf
    except ImportError as err:  # pragma: no cover - depends on local environment
        raise RuntimeError(
            "yfinance is not installed. Run `python3 -m pip install -r "
            "requirements.txt`."
        ) from err

    try:
        return yf.download(
            tickers=symbol,
            period=period,
            interval=interval,
            auto_adjust=False,
            actions=False,
            progress=False,
            threads=False,
            timeout=settings.pipeline.yfinance_timeout_seconds,
        )
    except Exception as err:
        raise RuntimeError(
            f"Yahoo Finance download failed for {symbol} "
            f"(period={period}, interval={interval}): {err}"
        ) from err


def _normalise_yfinance_ohlcv(
    frame: pd.DataFrame,
    *,
    symbol: str,
    timeframe: str,
    ascending: bool,
) -> pd.DataFrame:
    """Convert yfinance single/MultiIndex output to the pipeline OHLCV schema."""
    if frame is None or frame.empty:
        raise RuntimeError(
            f"Yahoo Finance returned no {timeframe} data for {symbol}. "
            "Verify the ticker symbol and try again later."
        )

    df = frame.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # yf.download may return (Price, Ticker) columns even for one ticker.
        if len(df.columns.get_level_values(-1).unique()) > 1:
            raise RuntimeError(
                f"Yahoo Finance returned multiple tickers for single symbol {symbol}."
            )
        df.columns = df.columns.get_level_values(0)

    df.columns = [str(column).strip().lower().replace(" ", "_") for column in df.columns]
    missing = [column for column in _OHLCV_COLUMNS if column not in df.columns]
    if missing:
        raise RuntimeError(
            f"Yahoo Finance {timeframe} data for {symbol} is missing columns: "
            f"{', '.join(missing)}"
        )

    df = df.loc[:, list(_OHLCV_COLUMNS)]
    for column in _OHLCV_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df.dropna(subset=["open", "high", "low", "close"], inplace=True)
    if df.empty:
        raise RuntimeError(
            f"Yahoo Finance returned no valid {timeframe} OHLC rows for {symbol}."
        )

    df.index = pd.to_datetime(df.index)
    df.sort_index(ascending=ascending, inplace=True)
    return df


# ------------------------------------------------------ intraday ------
def get_stock_data(
    symbol: str,
    interval: str | None = None,
    period: str | None = None,
) -> pd.DataFrame:
    """Fetch recent intraday OHLCV from Yahoo Finance.

    Defaults come from :class:`config.PipelineConfig` (5-minute bars over the
    latest 5 days). Verbose interval names such as ``"5min"`` are accepted
    and translated to yfinance's ``"5m"`` format.
    """
    interval = interval or settings.pipeline.yfinance_intraday_interval
    interval = _YFINANCE_INTERVAL_ALIASES.get(interval, interval)
    period = period or settings.pipeline.yfinance_intraday_period
    raw = _download_yfinance(symbol, period=period, interval=interval)
    return _normalise_yfinance_ohlcv(
        raw,
        symbol=symbol,
        timeframe="intraday",
        ascending=False,
    )


# -------------------------------------------------------- daily ------
def get_daily_data(
    symbol: str,
    period: str | None = None,
) -> pd.DataFrame:
    """Fetch daily OHLCV from Yahoo Finance for indicators and backtesting."""
    period = period or settings.pipeline.yfinance_daily_period
    raw = _download_yfinance(symbol, period=period, interval="1d")
    return _normalise_yfinance_ohlcv(
        raw,
        symbol=symbol,
        timeframe="daily",
        ascending=True,
    )


# ------------------------------------------------------- news --------
def get_latest_news(
    symbol: str,
    api_key: str,
    lookback_days: int = 7,
) -> list[dict[str, Any]]:
    """Fetch recent English news for ``symbol`` via News API."""
    from_date = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime(
        "%Y-%m-%d"
    )
    url = (
        "https://newsapi.org/v2/everything"
        f"?q={symbol}"
        f"&from={from_date}"
        "&language=en"
        "&sortBy=publishedAt"
        f"&apiKey={api_key}"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    payload = response.json()

    if payload.get("status") != "ok":
        raise ValueError(f"News API error for {symbol}: {payload}")

    return payload.get("articles", [])

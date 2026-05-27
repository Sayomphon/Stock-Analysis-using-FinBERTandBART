"""Stage 1 — External API wrappers (Alpha Vantage + News API).

Provides three public functions:

* :func:`get_stock_data`  — intraday OHLCV (1-min default), capped at
  ``outputsize=compact`` by default to avoid 11k-bar payloads.
* :func:`get_daily_data`  — daily OHLCV used by the technical indicators
  (so labels like ``pct_1d`` / ``rsi14`` / ``sma20`` actually mean *days*).
* :func:`get_latest_news` — News API ``/everything`` endpoint.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests

from config import settings


# ------------------------------------------------------ intraday ------
def get_stock_data(
    api_key: str,
    symbol: str,
    interval: str = "1min",
    outputsize: str | None = None,
) -> pd.DataFrame:
    """Fetch intraday OHLCV from Alpha Vantage.

    Parameters
    ----------
    outputsize
        ``"compact"`` (100 most-recent bars, the default) or ``"full"``
        (last 30 days — large payload, only use for backtests).
        ``None`` falls back to :attr:`PipelineConfig.intraday_outputsize`.
    """
    outputsize = outputsize or settings.pipeline.intraday_outputsize
    url = (
        "https://www.alphavantage.co/query"
        f"?function=TIME_SERIES_INTRADAY&symbol={symbol}"
        f"&interval={interval}&apikey={api_key}&outputsize={outputsize}"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    data = response.json()

    key = f"Time Series ({interval})"
    if key not in data:
        raise ValueError(f"Alpha Vantage intraday error for {symbol}: {data}")

    df = pd.DataFrame(data[key]).T.rename(
        columns={
            "1. open": "open",
            "2. high": "high",
            "3. low": "low",
            "4. close": "close",
            "5. volume": "volume",
        }
    ).astype(float)
    df.index = pd.to_datetime(df.index)
    df.sort_index(ascending=False, inplace=True)
    return df


# -------------------------------------------------------- daily ------
def get_daily_data(
    api_key: str,
    symbol: str,
    outputsize: str | None = None,
) -> pd.DataFrame:
    """Fetch daily OHLCV from Alpha Vantage.

    ``compact`` returns 100 days (enough for SMA20 / RSI14 / pct_30d).
    """
    outputsize = outputsize or settings.pipeline.daily_outputsize
    url = (
        "https://www.alphavantage.co/query"
        f"?function=TIME_SERIES_DAILY&symbol={symbol}"
        f"&apikey={api_key}&outputsize={outputsize}"
    )
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    data = response.json()

    key = "Time Series (Daily)"
    if key not in data:
        raise ValueError(f"Alpha Vantage daily error for {symbol}: {data}")

    df = pd.DataFrame(data[key]).T.rename(
        columns={
            "1. open": "open",
            "2. high": "high",
            "3. low": "low",
            "4. close": "close",
            "5. volume": "volume",
        }
    ).astype(float)
    df.index = pd.to_datetime(df.index)
    df.sort_index(ascending=True, inplace=True)
    return df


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

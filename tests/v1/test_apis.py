"""Unit tests for yfinance price-data normalisation and wrapper contracts."""
from __future__ import annotations

import pandas as pd
import pytest

from config import settings
from src import apis


# The autouse integration fixture patches these public functions after test
# collection. Keep their originals so this unit module can exercise the real
# wrappers while still sharing the global fixture.
_GET_DAILY_DATA = apis.get_daily_data
_GET_STOCK_DATA = apis.get_stock_data


def _raw_prices(*, multi_index: bool = False) -> pd.DataFrame:
    columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    if multi_index:
        columns = pd.MultiIndex.from_tuples((column, "AAPL") for column in columns)
    return pd.DataFrame(
        [
            [100.0, 102.0, 99.0, 101.0, 101.0, 1_000_000],
            [101.0, 104.0, 100.0, 103.0, 103.0, 1_200_000],
        ],
        index=pd.to_datetime(["2026-07-17", "2026-07-18"]),
        columns=columns,
    )


@pytest.mark.parametrize("multi_index", [False, True])
def test_normalise_yfinance_output_to_pipeline_schema(multi_index):
    result = apis._normalise_yfinance_ohlcv(
        _raw_prices(multi_index=multi_index),
        symbol="AAPL",
        timeframe="daily",
        ascending=True,
    )

    assert list(result.columns) == ["open", "high", "low", "close", "volume"]
    assert result.index.is_monotonic_increasing
    assert result.iloc[-1]["close"] == pytest.approx(103.0)


def test_get_daily_data_uses_configured_period(monkeypatch):
    captured = {}

    def fake_download(symbol, *, period, interval):
        captured.update(symbol=symbol, period=period, interval=interval)
        return _raw_prices()

    monkeypatch.setattr(apis, "_download_yfinance", fake_download)
    monkeypatch.setattr(settings.pipeline, "yfinance_daily_period", "1y")

    result = _GET_DAILY_DATA("AAPL")

    assert captured == {"symbol": "AAPL", "period": "1y", "interval": "1d"}
    assert result.index.is_monotonic_increasing


def test_get_intraday_data_translates_legacy_interval_and_sorts_descending(
    monkeypatch,
):
    captured = {}

    def fake_download(symbol, *, period, interval):
        captured.update(symbol=symbol, period=period, interval=interval)
        return _raw_prices()

    monkeypatch.setattr(apis, "_download_yfinance", fake_download)

    result = _GET_STOCK_DATA("AAPL", interval="5min", period="1d")

    assert captured == {"symbol": "AAPL", "period": "1d", "interval": "5m"}
    assert result.index.is_monotonic_decreasing


def test_empty_yfinance_response_has_actionable_error():
    with pytest.raises(RuntimeError, match="Verify the ticker symbol"):
        apis._normalise_yfinance_ohlcv(
            pd.DataFrame(),
            symbol="INVALID",
            timeframe="daily",
            ascending=True,
        )


def test_missing_ohlcv_column_is_rejected():
    raw = _raw_prices().drop(columns=["Volume"])

    with pytest.raises(RuntimeError, match="missing columns: volume"):
        apis._normalise_yfinance_ohlcv(
            raw,
            symbol="AAPL",
            timeframe="daily",
            ascending=True,
        )

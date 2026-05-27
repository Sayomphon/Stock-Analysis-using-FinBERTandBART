"""Unit tests for ``src/preprocessing.py``."""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    _rsi,
    aggregate_polarity,
    clean_text,
    compute_price_features,
    dedup_news,
    normalize_news,
    stance_from_polarity,
)


# ───────────────────────────────────────── clean_text ──────────────
@pytest.mark.parametrize(
    "raw, contains",
    [
        ("Apple beat earnings!", "Apple beat earnings!"),
        ("Visit https://example.com today", "today"),
        ("Email me at foo@bar.com please", "please"),
        ("AAPL: Q1 results (NASDAQ:AAPL)", "AAPL"),       # keeps colon + parens
        ("O'Reilly Auto Parts upgraded", "O'Reilly"),     # keeps apostrophe
        ("S&P 500 hits record", "S&P"),                    # keeps ampersand
    ],
)
def test_clean_text_keeps_finance_punctuation(raw, contains):
    out = clean_text(raw)
    assert contains in out


def test_clean_text_handles_none_and_empty():
    assert clean_text(None) == ""
    assert clean_text("") == ""
    assert clean_text("   ") == ""


def test_clean_text_strips_urls_and_emails():
    out = clean_text("Hello https://x.com and a@b.com end")
    assert "x.com" not in out
    assert "a@b.com" not in out
    assert "Hello" in out and "end" in out


# ───────────────────────────────────────── normalize_news / dedup ──
def test_normalize_news_drops_empty_records():
    raw = [
        {"title": "", "description": ""},
        {"title": "Good news", "description": "Stocks up.", "publishedAt": "2026-01-01T00:00:00Z"},
    ]
    out = normalize_news(raw)
    assert len(out) == 1
    assert out[0]["title"] == "Good news"


def test_dedup_news_keeps_unique():
    news = [
        {"title": "Apple beats earnings", "description": "EPS above consensus"},
        {"title": "Apple beats earnings expectations", "description": "EPS above consensus levels"},  # near-dup
        {"title": "Tesla launches new car", "description": "Model Z unveiled"},
    ]
    out = dedup_news(news, threshold=0.5)
    assert len(out) == 2


def test_dedup_news_passthrough_for_short_lists():
    assert dedup_news([]) == []
    one = [{"title": "x", "description": "y"}]
    assert dedup_news(one) == one


# ───────────────────────────────────────── _rsi ────────────────────
def test_rsi_returns_nan_when_too_few_samples():
    s = pd.Series([100.0, 101.0, 102.0])
    assert math.isnan(_rsi(s, period=14, min_samples=15))


def test_rsi_in_valid_range_for_a_realistic_series():
    rng = np.random.default_rng(0)
    series = pd.Series(100 + rng.normal(0, 1, 60).cumsum())
    val = _rsi(series, period=14, min_samples=15)
    assert not math.isnan(val)
    assert 0.0 <= val <= 100.0


def test_rsi_zero_loss_returns_100():
    # Strictly increasing series → no losses → RSI = 100
    series = pd.Series([float(i) for i in range(50)])
    val = _rsi(series, period=14, min_samples=15)
    assert val == 100.0


# ───────────────────────────────────────── compute_price_features ──
def test_compute_price_features_keys_and_types(mock_daily_df, mock_intraday_df):
    pf = compute_price_features(mock_daily_df, mock_intraday_df)
    expected = {
        "close", "pct_1d", "pct_5d", "pct_30d", "sma20", "ema10",
        "rsi14", "atr14", "vol_z", "day_high", "day_low",
    }
    assert set(pf.keys()) == expected
    for k, v in pf.items():
        assert isinstance(v, float), f"{k} is not float: {v!r}"


def test_compute_price_features_uses_intraday_for_latest_close(mock_daily_df, mock_intraday_df):
    pf_with = compute_price_features(mock_daily_df, mock_intraday_df)
    pf_no = compute_price_features(mock_daily_df, None)
    # Intraday close should differ from daily close (different mock seeds)
    assert pf_with["close"] != pf_no["close"]


def test_compute_price_features_returns_nan_on_short_daily(mock_intraday_df):
    short_daily = pd.DataFrame(
        {"open": [100.0], "high": [101.0], "low": [99.0], "close": [100.0], "volume": [1000.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-01-01")]),
    )
    pf = compute_price_features(short_daily, mock_intraday_df)
    # SMA20 / EMA10 / RSI14 / ATR14 all need ≥ 10-15 samples
    assert math.isnan(pf["sma20"])
    assert math.isnan(pf["rsi14"])
    assert math.isnan(pf["atr14"])


# ───────────────────────────────────────── aggregate_polarity ─────
def _item(polarity, impact="medium", age_days=0):
    return {
        "polarity": polarity,
        "impact": impact,
        "published_at": datetime.now(timezone.utc) - timedelta(days=age_days),
    }


def test_aggregate_polarity_empty_returns_zero():
    assert aggregate_polarity([]) == 0.0


def test_aggregate_polarity_single_item_equals_its_polarity():
    val = aggregate_polarity([_item(0.6, "medium", age_days=0)])
    assert abs(val - 0.6) < 1e-9


def test_aggregate_polarity_recent_outweighs_old():
    recent = _item(+1.0, "medium", age_days=0)
    old    = _item(-1.0, "medium", age_days=30)   # heavily decayed
    val = aggregate_polarity([recent, old], half_life_days=3.5)
    assert val > 0.5, f"recent positive news should dominate, got {val}"


def test_aggregate_polarity_high_impact_outweighs_low():
    pos_high = _item(+1.0, "high", age_days=0)
    neg_low  = _item(-1.0, "low",  age_days=0)
    val = aggregate_polarity([pos_high, neg_low])
    # high (1.5) vs low (0.5) → net should be positive
    assert val > 0.0


# ───────────────────────────────────────── stance_from_polarity ───
@pytest.mark.parametrize(
    "polarity, expected",
    [
        (0.50,  "BUY"),
        (0.16,  "BUY"),
        (0.10,  "HOLD"),
        (0.00,  "HOLD"),
        (-0.10, "HOLD"),
        (-0.20, "SELL"),
        (-0.99, "SELL"),
    ],
)
def test_stance_from_polarity_thresholds(polarity, expected):
    assert stance_from_polarity(polarity, threshold=0.15) == expected


def test_stance_from_polarity_nan_returns_hold():
    assert stance_from_polarity(float("nan")) == "HOLD"
    assert stance_from_polarity(None) == "HOLD"

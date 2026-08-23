"""Integration tests for the Gradio request handlers in ``webapp.py``.

We import the helper functions ``_run_analyze`` / ``_run_backtest`` directly
to avoid spinning up the Gradio server during tests. Gradio itself is
lazy-imported inside ``build_ui``, so these tests pass even when Gradio
isn't installed locally.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from webapp import _run_analyze, _run_backtest


# ─────────────────────────────────────── _run_analyze ──────────────
def test_run_analyze_returns_five_outputs_in_debate_mode():
    out = _run_analyze("AAPL", "1w", True)
    assert len(out) == 5
    header, bull, bear, news_df, chart = out

    assert isinstance(header, str) and "AAPL" in header
    assert any(badge in header for badge in ("🟢", "🔴", "🟡"))
    assert "Aggregate sentiment:" in header   # new in fixed pipeline
    assert isinstance(bull, str) and bull.strip()
    assert isinstance(bear, str) and bear.strip()
    assert isinstance(news_df, pd.DataFrame) and len(news_df) > 0
    assert {"Title", "Polarity", "Impact", "Horizon", "Rationale"} <= set(news_df.columns)
    assert isinstance(chart, go.Figure)


def test_run_analyze_without_debate_disables_bull_bear():
    header, bull, bear, news_df, chart = _run_analyze("AAPL", "1d", False)
    assert "AAPL" in header
    assert "synthesis mode" in bull.lower()
    assert "synthesis mode" in bear.lower()
    assert isinstance(news_df, pd.DataFrame)
    assert isinstance(chart, go.Figure)


def test_run_analyze_empty_symbol_returns_warning():
    header, *_middle, chart = _run_analyze("", "1w", True)
    assert "⚠️" in header
    assert chart is None


def test_run_analyze_lowercase_symbol_is_uppercased():
    header, *_ = _run_analyze("aapl", "1w", False)
    assert "AAPL" in header


# ─────────────────────────────────────── _run_backtest ─────────────
def test_run_backtest_returns_three_outputs():
    out = _run_backtest("AAPL", 15)
    assert len(out) == 3
    summary, chart, days_df = out

    assert isinstance(summary, str) and "Backtest" in summary
    assert "Hit rate" in summary
    assert "Sharpe" in summary
    assert isinstance(chart, go.Figure)
    assert isinstance(days_df, pd.DataFrame) and len(days_df) > 0
    assert {"Date", "#News", "Polarity", "Predicted", "Next-day %", "Hit"} <= set(days_df.columns)


def test_run_backtest_empty_symbol_returns_warning():
    summary, chart, days_df = _run_backtest("", 15)
    assert "⚠️" in summary
    assert chart is None
    assert days_df is None


def test_run_backtest_days_slider_respected():
    summary, chart, days_df = _run_backtest("AAPL", 7)
    assert "Days replayed" in summary
    assert len(days_df) <= 7


def test_run_backtest_caps_days_above_max():
    """Issue #6 fix: backtest_days > max_backtest_days should be silently
    capped rather than failing or returning empty data."""
    summary, chart, days_df = _run_backtest("AAPL", 100)
    # Should still complete with the capped window (22 by default)
    assert "Backtest" in summary
    assert len(days_df) <= 22

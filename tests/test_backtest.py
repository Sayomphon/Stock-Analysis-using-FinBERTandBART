"""Integration tests for the ``backtest`` pipeline."""
from __future__ import annotations

import pandas as pd
import pytest

from src.backtest import backtest
from src.display import render_backtest_equity_chart, render_backtest_text


# ───────────────────────────────────── happy paths ─────────────────
def test_backtest_returns_populated_result():
    bt = backtest("AAPL", backtest_days=15)

    assert bt.symbol == "AAPL"
    assert len(bt.days) > 0
    assert bt.equity_curve is not None
    assert len(bt.equity_curve) == len(bt.days)


def test_backtest_metrics_have_expected_keys_and_types():
    bt = backtest("AAPL", backtest_days=15)
    m = bt.metrics

    expected = {
        "n_days", "n_traded", "hit_rate", "avg_return_per_day",
        "cumulative_return", "annualized_sharpe", "max_drawdown",
    }
    assert set(m.keys()) == expected
    for k, v in m.items():
        assert isinstance(v, (int, float)), f"{k} is not numeric: {v!r}"


def test_backtest_hit_rate_is_in_unit_interval():
    bt = backtest("AAPL", backtest_days=15)
    assert 0.0 <= bt.metrics["hit_rate"] <= 1.0


def test_backtest_position_returns_are_consistent():
    """If stance is HOLD, position_return must be 0."""
    bt = backtest("AAPL", backtest_days=15)
    for d in bt.days:
        if d.predicted_stance == "HOLD":
            assert d.position_return == 0.0
        else:
            # BUY → +next_pct; SELL → −next_pct
            expected = (d.next_day_return_pct / 100.0) * (1 if d.predicted_stance == "BUY" else -1)
            assert abs(d.position_return - expected) < 1e-9


@pytest.mark.parametrize("days", [7, 14, 21])
def test_backtest_respects_days_window(days):
    bt = backtest("AAPL", backtest_days=days)
    # Eligible_dates is min(days, len-2) — but with our 60-day mock, expect ~= days
    assert len(bt.days) <= days


# ───────────────────────────────────── renderers ───────────────────
def test_render_backtest_text_shows_metrics():
    bt = backtest("AAPL", backtest_days=15)
    text = render_backtest_text(bt)
    assert "Backtest" in text
    assert "Hit rate" in text
    assert "Sharpe" in text


def test_render_backtest_chart_returns_figure():
    bt = backtest("AAPL", backtest_days=15)
    fig = render_backtest_equity_chart(bt)
    # Figure should have 2 traces: equity line + return bars
    assert len(fig.data) == 2
    assert fig.data[0].type == "scatter"
    assert fig.data[1].type == "bar"

"""Backtesting framework.

Replays the sentiment pipeline over the past N days and compares the
predicted direction to the actual next-day price movement.

Critical invariants
-------------------
* Uses the **same** :func:`src.preprocessing.aggregate_polarity` and
  :func:`src.preprocessing.stance_from_polarity` as the live pipeline,
  so backtest metrics actually reflect live behaviour.
* Score alignment is index-based (via :func:`src.stages.score_news`) so
  Gemma returning fewer / re-ordered items cannot corrupt the result.
* ``backtest_days`` is capped at :attr:`PipelineConfig.max_backtest_days`
  because the News API free tier exposes only ~30 days of history.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from config import settings
from src import apis
from src.preprocessing import (
    aggregate_polarity,
    dedup_news,
    normalize_news,
    stance_from_polarity,
)
from src.stages import score_news


# ------------------------------------------------------ data classes --
@dataclass
class BacktestDay:
    date: pd.Timestamp
    n_news: int
    aggregate_polarity: float
    predicted_stance: str        # BUY | HOLD | SELL
    next_day_return_pct: float   # actual next-day close-to-close %
    position_return: float       # what the strategy earned that day
    hit: bool                    # direction matched


@dataclass
class BacktestResult:
    symbol: str
    days: list[BacktestDay] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    equity_curve: pd.Series | None = None


# ------------------------------------------------------- helpers ------
def _position_return(stance: str, next_day_pct: float) -> float:
    """Long on BUY, short on SELL, flat on HOLD. Inputs %, output fraction."""
    r = next_day_pct / 100.0
    if stance == "BUY":
        return r
    if stance == "SELL":
        return -r
    return 0.0


def _compute_metrics(days: list[BacktestDay]) -> tuple[dict[str, float], pd.Series]:
    if not days:
        return {}, pd.Series(dtype=float)

    returns = np.array([d.position_return for d in days])
    dates = pd.DatetimeIndex([d.date for d in days])

    cum_equity = (1 + returns).cumprod()
    running_max = np.maximum.accumulate(cum_equity)
    drawdown = (cum_equity - running_max) / running_max

    mean_r = returns.mean()
    std_r = returns.std(ddof=0) + 1e-9
    sharpe = (mean_r / std_r) * np.sqrt(252)

    n_traded = sum(1 for d in days if d.predicted_stance != "HOLD")
    n_hit = sum(1 for d in days if d.predicted_stance != "HOLD" and d.hit)

    metrics = {
        "n_days": float(len(days)),
        "n_traded": float(n_traded),
        "hit_rate": (n_hit / n_traded) if n_traded else 0.0,
        "avg_return_per_day": float(mean_r),
        "cumulative_return": float(cum_equity[-1] - 1),
        "annualized_sharpe": float(sharpe),
        "max_drawdown": float(drawdown.min()),
    }
    return metrics, pd.Series(cum_equity, index=dates, name="equity")


# ------------------------------------------------------ public API ----
def backtest(
    symbol: str,
    backtest_days: int = 21,
    news_window_days: int = 7,
) -> BacktestResult:
    """Run a backtest on ``symbol`` for the most recent ``backtest_days`` days."""
    s = settings
    if not s.api.alpha_vantage_key or not s.api.news_api_key:
        raise RuntimeError(
            "Missing API keys. Set ALPHA_VANTAGE_KEY and NEWS_API_KEY in `.env`."
        )

    # Cap to NewsAPI free-tier safe range
    max_bt = s.pipeline.max_backtest_days
    if backtest_days > max_bt:
        print(
            f"⚠️  Capping backtest_days {backtest_days} → {max_bt} "
            f"(NewsAPI free-tier limit; {max_bt} = ~30 − {news_window_days} − 1)."
        )
        backtest_days = max_bt

    # 1. Daily prices --------------------------------------------------
    print(f"📥 [1/4] Fetching daily prices for {symbol} ...")
    daily_df = _fetch_daily(symbol, s.api.alpha_vantage_key)
    if len(daily_df) < backtest_days + 2:
        raise RuntimeError(
            f"Need at least {backtest_days + 2} days of price history, got {len(daily_df)}"
        )

    # 2. News (full window for the entire backtest range) -------------
    full_news_window = backtest_days + news_window_days
    print(f"📰 [2/4] Fetching news (last {full_news_window} days) ...")
    raw_news = apis.get_latest_news(
        symbol, s.api.news_api_key, lookback_days=full_news_window
    )
    news = normalize_news(raw_news)
    news = dedup_news(news, threshold=s.pipeline.news_dedup_threshold)

    if not news:
        raise RuntimeError("No news returned for backtest range.")

    # 3. Score every news item ONCE with Gemma 4 ----------------------
    print(f"🔍 [3/4] Scoring {len(news)} news items with Gemma 4 (one-shot) ...")
    scores = score_news(symbol, news)
    # score_news guarantees alignment (len(scores) == len(news)).

    # Merge publish dates onto the scored items so aggregate_polarity
    # can do time-decay correctly. Drop rows whose date doesn't parse.
    scored_news: list[dict[str, Any]] = []
    for n, sc in zip(news, scores):
        pub = pd.to_datetime(n.get("published_at"), utc=True, errors="coerce")
        if pd.isna(pub):
            continue
        scored_news.append({
            "published_at": pub,
            "polarity": float(sc.get("polarity", 0.0) or 0.0),
            "impact": sc.get("impact", "medium"),
            "title": sc.get("title", n.get("title", "")),
        })

    # 4. Walk the backtest window -------------------------------------
    print(f"⏮️  [4/4] Replaying last {backtest_days} trading days ...")
    daily_df = daily_df.sort_index(ascending=True)
    closes = daily_df["close"]
    daily_pct = closes.pct_change() * 100

    eligible_dates = daily_df.index[-(backtest_days + 1):-1]

    days: list[BacktestDay] = []
    for d in eligible_dates:
        d_utc = (
            pd.Timestamp(d).tz_localize("UTC")
            if pd.Timestamp(d).tz is None
            else pd.Timestamp(d)
        )

        window_start = d_utc - timedelta(days=news_window_days)
        window_news = [
            n for n in scored_news if window_start <= n["published_at"] <= d_utc
        ]
        if not window_news:
            continue

        # Unified aggregation — same code as the live pipeline
        agg_pol = aggregate_polarity(
            window_news,
            reference_time=d_utc,
            half_life_days=s.pipeline.time_decay_half_life_days,
            impact_weights=s.pipeline.impact_weights,
        )
        stance = stance_from_polarity(agg_pol, threshold=s.pipeline.stance_threshold)

        next_idx = daily_df.index.get_loc(d) + 1
        if next_idx >= len(daily_df):
            continue
        next_pct = float(daily_pct.iloc[next_idx])

        pos_r = _position_return(stance, next_pct)
        hit = (
            (stance == "BUY" and next_pct > 0)
            or (stance == "SELL" and next_pct < 0)
        )

        days.append(
            BacktestDay(
                date=pd.Timestamp(d),
                n_news=len(window_news),
                aggregate_polarity=agg_pol,
                predicted_stance=stance,
                next_day_return_pct=next_pct,
                position_return=pos_r,
                hit=hit,
            )
        )

    metrics, equity = _compute_metrics(days)
    return BacktestResult(symbol=symbol, days=days, metrics=metrics, equity_curve=equity)


# ----------------------------------------------------- helpers -------
def _fetch_daily(symbol: str, api_key: str) -> pd.DataFrame:
    """Thin wrapper around :func:`apis.get_daily_data` (kept for back-compat
    with the test suite that patches ``src.backtest._fetch_daily``).
    """
    return apis.get_daily_data(api_key, symbol)

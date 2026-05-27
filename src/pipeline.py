"""End-to-end orchestrator.

Wires together:
    Stage 1  apis.get_daily_data + apis.get_stock_data + apis.get_latest_news
    Stage 2  preprocessing (clean, dedup, time-decay, price features,
             aggregate polarity)
    Stage 3  stages.score_news       — Gemma 4
    Stage 4  agents.debate           — Bull / Bear / Judge (default)
             OR stages.synthesize    — single-call fallback
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from config import settings
from src import apis
from src.preprocessing import (
    aggregate_polarity,
    apply_time_decay,
    compute_price_features,
    dedup_news,
    normalize_news,
)
from src.stages import score_news


@dataclass
class AnalysisResult:
    symbol: str
    horizon: str
    price_features: dict[str, float]
    stock_df: pd.DataFrame           # intraday — used for chart rendering
    daily_df: pd.DataFrame           # daily — basis for technical features
    news: list[dict[str, Any]]
    news_scores: list[dict[str, Any]]
    aggregate_polarity: float = 0.0
    advice: dict[str, Any] = field(default_factory=dict)
    debate_mode: bool = True


def analyze(
    symbol: str,
    horizon: str = "1w",
    use_debate: bool = True,
) -> AnalysisResult:
    """Run the full pipeline.

    Parameters
    ----------
    symbol
        Ticker (e.g. ``"AAPL"``).
    horizon
        Investment horizon hint (``"1d" | "1w" | "1m"``).
    use_debate
        If True (default) Stage 4 runs the multi-agent Bull/Bear/Judge debate.
        If False, runs the original single-call ``synthesize``.
    """
    s = settings
    if not s.api.alpha_vantage_key or not s.api.news_api_key:
        raise RuntimeError(
            "Missing API keys. Set ALPHA_VANTAGE_KEY and NEWS_API_KEY in `.env`."
        )

    # ---------- Stage 1: data ------------------------------------------
    print(f"📥 [1/4] Fetching daily + intraday prices and news for {symbol} ...")
    daily_df = apis.get_daily_data(s.api.alpha_vantage_key, symbol)
    intraday_df = apis.get_stock_data(s.api.alpha_vantage_key, symbol)
    raw_articles = apis.get_latest_news(
        symbol,
        s.api.news_api_key,
        lookback_days=s.pipeline.news_lookback_days,
    )

    # ---------- Stage 2: pre-process -----------------------------------
    print("🧹 [2/4] Cleaning + dedup + price features ...")
    news = normalize_news(raw_articles)
    news = dedup_news(news, threshold=s.pipeline.news_dedup_threshold)
    news = apply_time_decay(news, half_life_days=s.pipeline.time_decay_half_life_days)
    news = sorted(news, key=lambda n: n["weight"], reverse=True)[: s.pipeline.news_top_k]

    price_features = compute_price_features(
        daily_df=daily_df,
        intraday_df=intraday_df,
        min_rsi_samples=s.pipeline.min_rsi_samples,
        min_sma_samples=s.pipeline.min_sma_samples,
    )

    # ---------- Stage 3: per-news scoring (Gemma) ----------------------
    print(f"🔍 [3/4] Scoring {len(news)} news items with Gemma 4 ...")
    news_scores = score_news(symbol, news)

    # Merge publish dates back in so the aggregator can time-decay them.
    scored_with_dates = []
    for i, sc in enumerate(news_scores):
        merged = dict(sc)
        if i < len(news):
            merged.setdefault("published_at", news[i].get("published_at"))
        scored_with_dates.append(merged)

    agg_pol = aggregate_polarity(
        scored_with_dates,
        half_life_days=s.pipeline.time_decay_half_life_days,
        impact_weights=s.pipeline.impact_weights,
    )

    # ---------- Stage 4: synthesis (Gemma — debate or single) ----------
    if use_debate:
        print("🗣️  [4/4] Running Bull vs Bear debate ...")
        from src.agents import debate
        advice = debate(
            symbol, price_features, news_scores, horizon=horizon,
            aggregate_polarity=agg_pol,
        )
    else:
        print("🧠 [4/4] Synthesising final advice (single-call) ...")
        from src.stages import synthesize
        advice = synthesize(
            symbol, price_features, news_scores, horizon=horizon,
            aggregate_polarity=agg_pol,
        )

    return AnalysisResult(
        symbol=symbol,
        horizon=horizon,
        price_features=price_features,
        stock_df=intraday_df,
        daily_df=daily_df,
        news=news,
        news_scores=news_scores,
        aggregate_polarity=float(agg_pol),
        advice=advice,
        debate_mode=use_debate,
    )

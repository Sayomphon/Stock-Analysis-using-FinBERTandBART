"""Stage 4 (alt) — Multi-agent Bull vs Bear debate.

    Bull   →  builds the strongest BUY case
    Bear   →  builds the strongest SELL case
    Judge  →  reads both, decides final stance + confidence

The judge consumes a **deterministic aggregate polarity** (computed by
:func:`src.preprocessing.aggregate_polarity`) so the live and backtest
paths agree on the underlying signal.
"""
from __future__ import annotations

import json
from typing import Any

from src.gemma import generate, generate_json


# --------------------------------------------------------- helpers -----
def _format_context(
    symbol: str,
    price_features: dict[str, float],
    news_scores: list[dict[str, Any]],
    horizon: str,
) -> str:
    return (
        f"SYMBOL: {symbol}\n"
        f"HORIZON: {horizon}\n\n"
        "PRICE FEATURES:\n"
        f"{json.dumps(price_features, indent=2, default=str)}\n\n"
        "PER-NEWS ANALYSIS:\n"
        f"{json.dumps(news_scores, indent=2, default=str)}"
    )


def _argue(
    role: str,
    direction: str,
    symbol: str,
    price_features: dict[str, float],
    news_scores: list[dict[str, Any]],
    horizon: str,
) -> str:
    """Shared template for Bull and Bear prompts."""
    ctx = _format_context(symbol, price_features, news_scores, horizon)
    prompt = f"""You are a {role} equity analyst. Build the STRONGEST possible {direction} case for {symbol}.

{ctx}

Write 3-5 numbered arguments. Each argument MUST:
- cite specific data (a price feature OR a news item index)
- explain the causal mechanism (why this drives the price)
- estimate magnitude or timing if possible

Finish with a one-sentence summary. Plain text only — do NOT output JSON."""
    return generate(prompt, max_new_tokens=600)


# ------------------------------------------------------- agents --------
def bull_argument(
    symbol: str,
    price_features: dict[str, float],
    news_scores: list[dict[str, Any]],
    horizon: str = "1w",
) -> str:
    return _argue("bullish", "BUY", symbol, price_features, news_scores, horizon)


def bear_argument(
    symbol: str,
    price_features: dict[str, float],
    news_scores: list[dict[str, Any]],
    horizon: str = "1w",
) -> str:
    return _argue("bearish", "SELL", symbol, price_features, news_scores, horizon)


def judge_verdict(
    symbol: str,
    price_features: dict[str, float],
    news_scores: list[dict[str, Any]],
    bull_case: str,
    bear_case: str,
    horizon: str = "1w",
    aggregate_polarity: float | None = None,
) -> dict[str, Any]:
    ctx = _format_context(symbol, price_features, news_scores, horizon)
    agg_block = (
        f"\nAGGREGATE SENTIMENT (deterministic, time-decay + impact weighted): "
        f"{aggregate_polarity:+.3f}"
        if aggregate_polarity is not None
        else ""
    )

    prompt = f"""You are an impartial senior portfolio manager. Two analysts have presented their cases for {symbol}.

{ctx}{agg_block}

BULL CASE:
{bull_case}

BEAR CASE:
{bear_case}

Weigh both sides honestly. Decide a final stance. Respond as JSON:
{{
  "stance": "BUY" | "HOLD" | "SELL",
  "confidence": <float 0.0..1.0>,
  "aggregate_sentiment": <float -1.0..1.0>,
  "winning_side": "bull" | "bear" | "balanced",
  "strongest_bull_point": <short paraphrase>,
  "strongest_bear_point": <short paraphrase>,
  "reasoning": <2-3 sentences explaining the verdict>,
  "key_risks": [<string>, ...],
  "catalysts": [<string>, ...],
  "suggested_horizon": "1d" | "1w" | "1m"
}}"""
    verdict = generate_json(prompt, max_new_tokens=900)
    # Override Gemma's aggregate with the deterministic one to keep
    # live and backtest in sync.
    if aggregate_polarity is not None and isinstance(verdict, dict):
        verdict["aggregate_sentiment"] = float(aggregate_polarity)
    return verdict


# ------------------------------------------------------ orchestration --
def debate(
    symbol: str,
    price_features: dict[str, float],
    news_scores: list[dict[str, Any]],
    horizon: str = "1w",
    aggregate_polarity: float | None = None,
) -> dict[str, Any]:
    """Run Bull → Bear → Judge. Returns the judge's verdict with transcripts."""
    print("  🐂 Bull agent arguing ...")
    bull = bull_argument(symbol, price_features, news_scores, horizon)

    print("  🐻 Bear agent arguing ...")
    bear = bear_argument(symbol, price_features, news_scores, horizon)

    print("  ⚖️  Judge deciding ...")
    verdict = judge_verdict(
        symbol,
        price_features,
        news_scores,
        bull,
        bear,
        horizon,
        aggregate_polarity=aggregate_polarity,
    )

    verdict["bull_case"] = bull
    verdict["bear_case"] = bear
    return verdict

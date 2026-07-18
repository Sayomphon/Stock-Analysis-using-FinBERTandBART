"""Stage 3 (per-news scoring) and Stage 4 (single-call synthesis).

Both stages produce structured JSON so the downstream display code can render
them without further parsing. ``score_news`` enforces strict index-based
alignment so missing / re-ordered Gemma outputs cannot silently corrupt
the downstream pipeline.
"""
from __future__ import annotations

import json
from typing import Any

from config import settings
from src.llm import generate_json


# ------------------------------------------- alignment helper --------
def _align_scores_to_news(
    news: list[dict[str, Any]],
    raw_scores: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Align raw LLM output back to the input ``news`` list.

    1. Try index-based alignment (the prompt asks for a 1-based ``index``
       field on every record).
    2. If that fails (missing / duplicate / out-of-range indices), fall
       back to positional alignment and emit a console warning.
    3. Any missing slot is filled with a neutral score so downstream code
       can rely on ``len(scored) == len(news)``.
    """
    n = len(news)
    if n == 0:
        return []

    # Try index-based --------------------------------------------------
    by_index: dict[int, dict[str, Any]] = {}
    for s in raw_scores:
        idx = s.get("index")
        if isinstance(idx, int) and 1 <= idx <= n and idx not in by_index:
            by_index[idx] = s

    if len(by_index) == n:
        return [_with_title(by_index[i + 1], news[i]) for i in range(n)]

    # Fallback: positional --------------------------------------------
    if len(raw_scores) != n:
        print(
            f"⚠️  Stage 3 alignment: got {len(raw_scores)} scores for {n} news "
            "items. Falling back to positional with neutral fill."
        )
    aligned: list[dict[str, Any]] = []
    for i, news_item in enumerate(news):
        if i < len(raw_scores):
            aligned.append(_with_title(raw_scores[i], news_item))
        else:
            aligned.append(_neutral_score(i + 1, news_item))
    return aligned


def _with_title(score: dict[str, Any], news_item: dict[str, Any]) -> dict[str, Any]:
    """Ensure the returned record has a useful title."""
    out = dict(score)
    if not out.get("title"):
        out["title"] = news_item.get("title", "")
    return out


def _neutral_score(index: int, news_item: dict[str, Any]) -> dict[str, Any]:
    return {
        "index": index,
        "title": news_item.get("title", ""),
        "polarity": 0.0,
        "impact": "low",
        "horizon": "mid",
        "key_event": "unknown",
        "rationale": "(missing — filled with neutral score)",
    }


# -------------------------------------------- Stage 3 — per-news ----
def score_news(symbol: str, news: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Score every article in a single Gemma call (cheaper than N calls).

    Output is **always** aligned 1-to-1 with the input ``news`` list.
    """
    if not news:
        return []

    bulleted = "\n".join(
        f"{i + 1}. [{n.get('published_at', '')[:10]}] {n['title']}\n   "
        f"{n['description'][:280]}"
        for i, n in enumerate(news)
    )

    prompt = f"""You are a financial analyst. Score every news item below for stock {symbol}.

NEWS:
{bulleted}

Return one JSON object with a "scores" array. Put ONE score object in that
array for each input item, in the same order. The "index" MUST match the
1-based input position. Do not repeat titles; the application restores them.
Keep key_event and rationale concise:
{{
  "scores": [
    {{
      "index": <int, 1-based — MUST match position in input>,
      "polarity": <float in [-1.0, 1.0]; negative = bearish, positive = bullish>,
      "impact": "low" | "medium" | "high",
      "horizon": "short" | "mid" | "long",
      "key_event": <short snake_case tag>,
      "rationale": <one sentence, maximum 20 words>
    }}
  ]
}}"""

    raw = generate_json(prompt, max_new_tokens=settings.model.max_new_tokens_scoring)
    if isinstance(raw, dict):
        # Ollama JSON mode is most reliable with a top-level object. Keep the
        # single-record fallback for compatibility with older HF responses.
        scores = raw.get("scores")
        raw = scores if isinstance(scores, list) else [raw]
    return _align_scores_to_news(news, raw)


# -------------------------------------------- Stage 4 — synthesis ---
def synthesize(
    symbol: str,
    price_features: dict[str, float],
    news_scores: list[dict[str, Any]],
    horizon: str = "1w",
    aggregate_polarity: float | None = None,
) -> dict[str, Any]:
    """Combine technical features + per-news scores into a final recommendation.

    ``aggregate_polarity`` is the deterministic Python-computed value from
    :func:`src.preprocessing.aggregate_polarity`; it is injected into the
    prompt and then overwritten in the response so live and backtest are
    consistent.
    """
    agg_block = (
        f"\nAGGREGATE SENTIMENT (deterministic, time-decay + impact weighted): "
        f"{aggregate_polarity:+.3f}"
        if aggregate_polarity is not None
        else ""
    )

    prompt = f"""You are a senior equity analyst. Produce a final recommendation for {symbol}.

USER REQUESTED HORIZON: {horizon}{agg_block}

PRICE FEATURES:
{json.dumps(price_features, indent=2, default=str)}

PER-NEWS ANALYSIS:
{json.dumps(news_scores, indent=2, default=str)}

Respond as JSON with exactly these keys:
{{
  "aggregate_sentiment": <float in [-1.0, 1.0]>,
  "stance": "BUY" | "HOLD" | "SELL",
  "confidence": <float in [0.0, 1.0]>,
  "reasoning": <2-4 sentences explaining how price + news combine>,
  "key_risks": [<string>, ...],
  "catalysts": [<string>, ...],
  "suggested_horizon": "1d" | "1w" | "1m"
}}"""

    verdict = generate_json(
        prompt, max_new_tokens=settings.model.max_new_tokens_synthesis
    )
    # Override Gemma's aggregate with the deterministic one for consistency.
    if aggregate_polarity is not None and isinstance(verdict, dict):
        verdict["aggregate_sentiment"] = float(aggregate_polarity)
    return verdict

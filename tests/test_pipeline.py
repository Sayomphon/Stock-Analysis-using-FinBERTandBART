"""Integration tests for the end-to-end ``analyze`` pipeline."""
from __future__ import annotations

import pytest

from src.display import render_advice_text, render_debate_transcript, render_news_table
from src.pipeline import analyze


# ───────────────────────────────────── happy paths ─────────────────
def test_analyze_with_debate_returns_full_result():
    result = analyze("AAPL", horizon="1w", use_debate=True)

    # Top-level shape
    assert result.symbol == "AAPL"
    assert result.horizon == "1w"
    assert result.debate_mode is True

    # Price features
    pf = result.price_features
    for key in ("close", "pct_1d", "pct_5d", "rsi14", "sma20", "ema10", "atr14"):
        assert key in pf, f"missing price feature: {key}"
        assert isinstance(pf[key], float)

    # News + per-news scores
    assert len(result.news) > 0, "no news retained after pre-processing"
    assert len(result.news_scores) > 0, "no news scored"
    for n in result.news_scores:
        assert -1.0 <= float(n["polarity"]) <= 1.0
        assert n["impact"] in ("low", "medium", "high")
        assert n["horizon"] in ("short", "mid", "long")

    # Advice (judge verdict)
    a = result.advice
    assert a["stance"] in ("BUY", "HOLD", "SELL")
    assert 0.0 <= float(a["confidence"]) <= 1.0
    assert "bull_case" in a and a["bull_case"].strip()
    assert "bear_case" in a and a["bear_case"].strip()
    assert "winning_side" in a


def test_analyze_without_debate_uses_synthesis():
    result = analyze("AAPL", horizon="1w", use_debate=False)
    assert result.debate_mode is False
    assert result.advice["stance"] in ("BUY", "HOLD", "SELL")
    # Synthesis path does NOT add bull/bear transcripts
    assert "bull_case" not in result.advice
    assert "bear_case" not in result.advice


@pytest.mark.parametrize("horizon", ["1d", "1w", "1m"])
def test_analyze_accepts_all_horizons(horizon):
    result = analyze("NVDA", horizon=horizon, use_debate=False)
    assert result.horizon == horizon


# ───────────────────────────────────── renderers ───────────────────
def test_render_advice_text_includes_stance_and_price():
    result = analyze("AAPL", horizon="1w", use_debate=True)
    text = render_advice_text(result)
    assert result.symbol in text
    assert result.advice["stance"] in text
    assert "Reasoning:" in text


def test_render_debate_transcript_shows_both_sides_when_debate_on():
    result = analyze("AAPL", horizon="1w", use_debate=True)
    transcript = render_debate_transcript(result)
    assert "🐂 BULL" in transcript
    assert "🐻 BEAR" in transcript


def test_render_debate_transcript_fallback_when_debate_off():
    result = analyze("AAPL", horizon="1w", use_debate=False)
    transcript = render_debate_transcript(result)
    assert "no debate transcript" in transcript


def test_render_news_table_has_one_line_per_news():
    result = analyze("AAPL", horizon="1w", use_debate=False)
    table = render_news_table(result.news_scores)
    # At least one ▲/▼/▬ row per scored news item
    arrow_count = sum(table.count(a) for a in ("▲", "▼", "▬"))
    assert arrow_count >= len(result.news_scores)


# ───────────────────────────────────── failure modes ───────────────
def test_analyze_without_api_keys_raises(monkeypatch):
    from config import settings

    monkeypatch.setattr(settings.api, "alpha_vantage_key", "")
    monkeypatch.setattr(settings.api, "news_api_key", "")

    with pytest.raises(RuntimeError, match="Missing API keys"):
        analyze("AAPL", horizon="1w")

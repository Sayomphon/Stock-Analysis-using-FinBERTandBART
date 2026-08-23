"""Shared fixtures for integration tests.

Every test uses mock data so the suite runs in < 1 second on any machine —
no GPU, no API keys, no internet required.

The ``patch_external`` fixture is auto-applied (``autouse=True``) to every
test in this directory. It replaces:

* ``src.apis.get_stock_data``   → returns deterministic yfinance-like intraday data
* ``src.apis.get_daily_data``   → returns deterministic yfinance-like daily data
* ``src.apis.get_latest_news``  → returns a fixed list of 8 fake articles
* ``src.backtest._fetch_daily`` → returns the same daily DataFrame
* ``src.llm.generate*``         → fake LLM output (dispatcher level)
* ``src.stages.generate_json``  → fake LLM JSON output
* ``src.agents.generate``       → fake LLM text output (Bull / Bear)
* ``src.agents.generate_json``  → fake LLM JSON output (Judge)

It also injects fake API keys into ``config.settings`` so the
``analyze`` / ``backtest`` entry points don't bail out.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest


# ───────────────────────────────────────────────── mock data ────────
def _mock_intraday_df(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed=42)
    start_price = 180.0
    closes = start_price + rng.normal(0, 0.5, n).cumsum()
    end_time = datetime.now()
    times = [end_time - timedelta(minutes=i) for i in range(n)][::-1]
    df = pd.DataFrame(
        {
            "open": closes + rng.normal(0, 0.2, n),
            "high": closes + np.abs(rng.normal(0, 0.4, n)),
            "low": closes - np.abs(rng.normal(0, 0.4, n)),
            "close": closes,
            "volume": rng.integers(800_000, 2_500_000, n).astype(float),
        },
        index=pd.DatetimeIndex(times),
    )
    return df.sort_index(ascending=False)


def _mock_daily_df(n: int = 60) -> pd.DataFrame:
    rng = np.random.default_rng(seed=43)
    start_price = 180.0
    closes = start_price + rng.normal(0, 2.0, n).cumsum()
    end_date = pd.Timestamp.now().normalize()
    dates = pd.date_range(end=end_date, periods=n, freq="B")
    return pd.DataFrame(
        {
            "open": closes + rng.normal(0, 0.5, n),
            "high": closes + np.abs(rng.normal(0, 1.0, n)),
            "low": closes - np.abs(rng.normal(0, 1.0, n)),
            "close": closes,
            "volume": rng.integers(800_000, 2_500_000, n).astype(float),
        },
        index=dates,
    ).sort_index(ascending=True)


def _mock_articles(n: int = 8) -> list[dict]:
    base_titles = [
        "Company beats Q1 earnings expectations",
        "New product launch drives pre-orders",
        "EU antitrust probe widens",
        "Analyst upgrades rating to Buy",
        "Supply chain delay reported",
        "Announces $5B buyback",
        "Insider trading investigation",
        "AI feature drives engagement",
    ]
    descs = [
        "EPS came in 12% above consensus driven by services revenue growth.",
        "Pre-order volume up 18% year over year in early indicators.",
        "Potential fines and forced policy changes for the Services unit.",
        "Morgan Stanley cites strong AI roadmap and capital return programme.",
        "Minor delay flagged but no impact on quarterly guidance.",
        "Board approves new buyback programme spread over 24 months.",
        "SEC opens informal inquiry into executive trades; no charges yet.",
        "Daily active users grew 22% after the AI rollout in Q4.",
    ]
    now = datetime.now(timezone.utc)
    return [
        {
            "title": titles_d[0],
            "description": titles_d[1],
            "publishedAt": (now - timedelta(days=i)).isoformat(),
            "source": {"name": "MockSource"},
            "url": f"https://example.com/news/{i}",
        }
        for i, titles_d in enumerate(zip(base_titles[:n], descs[:n]))
    ]


_FIXED_POLARITIES = [0.78, 0.62, -0.45, 0.55, -0.30, 0.40, -0.55, 0.50]
_FIXED_IMPACTS = ["high", "medium", "medium", "low", "low", "medium", "high", "medium"]
_FIXED_HORIZONS = ["mid", "short", "long", "mid", "short", "mid", "long", "mid"]


def _mock_news_scores(news: list[dict]) -> list[dict]:
    """Deterministic fake Gemma per-news scores (parallel to the input)."""
    out = []
    for i, n in enumerate(news):
        out.append(
            {
                "index": i + 1,
                "title": n.get("title", "") if isinstance(n, dict) else "",
                "polarity": _FIXED_POLARITIES[i % len(_FIXED_POLARITIES)],
                "impact": _FIXED_IMPACTS[i % len(_FIXED_IMPACTS)],
                "horizon": _FIXED_HORIZONS[i % len(_FIXED_HORIZONS)],
                "key_event": "mock_event",
                "rationale": f"Mock rationale for item {i + 1}.",
            }
        )
    return out


_MOCK_BULL = (
    "1. Earnings beat (news #1) — EPS 12% above consensus signals operating leverage.\n"
    "2. Positive RSI and price > SMA20 confirm bullish momentum.\n"
    "3. New buyback (news #6) returns capital and supports the share price.\n"
    "Summary: Strong fundamentals + technical confirmation make a clear BUY case."
)

_MOCK_BEAR = (
    "1. EU antitrust (news #3) threatens Services margin long-term.\n"
    "2. Insider investigation (news #7) introduces governance risk.\n"
    "3. Elevated ATR shows uncertainty.\n"
    "Summary: Regulatory + governance headwinds outweigh near-term momentum."
)

_MOCK_VERDICT = {
    "stance": "BUY",
    "confidence": 0.71,
    "aggregate_sentiment": 0.32,
    "winning_side": "bull",
    "strongest_bull_point": "EPS beat with operating leverage",
    "strongest_bear_point": "EU antitrust risk",
    "reasoning": "Mock reasoning: earnings + buyback dominate the regulatory drag in the 1-week window.",
    "key_risks": ["EU antitrust ruling", "Insider probe headlines"],
    "catalysts": ["Q1 earnings beat", "$5B buyback announcement"],
    "suggested_horizon": "1w",
}

_MOCK_SYNTHESIS = {
    "aggregate_sentiment": 0.32,
    "stance": "BUY",
    "confidence": 0.71,
    "reasoning": "Mock single-call synthesis.",
    "key_risks": ["EU antitrust"],
    "catalysts": ["Earnings beat"],
    "suggested_horizon": "1w",
}


# ───────────────────────────────────────────────── fixtures ─────────
@pytest.fixture
def mock_intraday_df():
    return _mock_intraday_df()


@pytest.fixture
def mock_daily_df():
    return _mock_daily_df()


@pytest.fixture
def mock_articles():
    return _mock_articles()


@pytest.fixture(autouse=True)
def patch_external(monkeypatch, mock_intraday_df, mock_daily_df, mock_articles):
    """Patch all external IO + Gemma so tests run fast and offline."""
    # Settings — supply fake keys so analyze() / backtest() don't bail out
    from config import settings

    monkeypatch.setattr(settings.api, "news_api_key", "FAKE_NEWS_KEY")
    monkeypatch.setattr(settings.api, "hf_token", "FAKE_HF_TOKEN")

    # External data providers
    monkeypatch.setattr(
        "src.apis.get_stock_data",
        lambda sym, interval=None, period=None: mock_intraday_df.copy(),
    )
    monkeypatch.setattr(
        "src.apis.get_daily_data",
        lambda sym, period=None: mock_daily_df.copy(),
    )
    monkeypatch.setattr(
        "src.apis.get_latest_news",
        lambda sym, key, lookback_days=7: list(mock_articles),
    )
    # backtest._fetch_daily delegates to apis.get_daily_data but the test
    # suite historically patched it directly — keep both paths working.
    monkeypatch.setattr(
        "src.backtest._fetch_daily",
        lambda sym: mock_daily_df.copy(),
    )

    # LLM — never invoke a real backend (no GPU, no Ollama server, no network)
    def _fake_generate(prompt: str, max_new_tokens: int = 512) -> str:
        p = prompt.lower()
        if "bullish equity analyst" in p:
            return _MOCK_BULL
        if "bearish equity analyst" in p:
            return _MOCK_BEAR
        return "Mock generate output."

    def _fake_generate_json(prompt: str, max_new_tokens: int = 1024):
        if "two analysts have presented their cases" in prompt.lower():
            return dict(_MOCK_VERDICT)
        if "score every news item" in prompt.lower():
            import re
            count = len(re.findall(r"^\d+\.\s", prompt, flags=re.MULTILINE))
            count = max(1, count)
            fake_news = [{"title": f"news{i + 1}"} for i in range(count)]
            return _mock_news_scores(fake_news)
        if "produce a final recommendation" in prompt.lower():
            return dict(_MOCK_SYNTHESIS)
        return {}

    monkeypatch.setattr("src.llm.generate", _fake_generate)
    monkeypatch.setattr("src.llm.generate_json", _fake_generate_json)
    monkeypatch.setattr("src.agents.generate", _fake_generate)
    monkeypatch.setattr("src.agents.generate_json", _fake_generate_json)
    monkeypatch.setattr("src.stages.generate_json", _fake_generate_json)

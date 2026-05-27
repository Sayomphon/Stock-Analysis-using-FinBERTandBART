"""Stage 2 — Pure-Python pre-processing (no model required).

Provides the building blocks consumed by ``pipeline.analyze`` *and*
``backtest.backtest`` — both call the same helpers so live behaviour and
backtest behaviour stay consistent.

Public helpers
--------------
* :func:`clean_text`              — strip URLs / emails / weird symbols.
* :func:`normalize_news`          — flatten the News API payload.
* :func:`dedup_news`              — TF-IDF cosine dedup (greedy).
* :func:`apply_time_decay`        — attach ``weight`` per article.
* :func:`compute_price_features`  — daily features + latest intraday close.
* :func:`aggregate_polarity`      — single source of truth for aggregating
                                    per-news polarity into one number.
* :func:`stance_from_polarity`    — same mapping used by live + backtest.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ----------------------------------------------------------- text -----
_URL_RE = re.compile(r"http\S+")
_EMAIL_RE = re.compile(r"\S+@\S+")
# Keep finance-relevant punctuation: . , ! ? $ % : ( ) ' & / - @ #
_SPECIAL_RE = re.compile(r"[^A-Za-z0-9\s.,!?$%:()'&/\-@#]+")
_WS_RE = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    """Strip URLs / emails / weird symbols. Keep finance punctuation."""
    if not text:
        return ""
    text = _URL_RE.sub("", text)
    text = _EMAIL_RE.sub("", text)
    text = _SPECIAL_RE.sub(" ", text)   # replace with space, not empty (keeps word boundaries)
    return _WS_RE.sub(" ", text).strip()


# ----------------------------------------------------------- news -----
def normalize_news(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten the News API payload into the shape used downstream."""
    out: list[dict[str, Any]] = []
    for a in articles:
        title = clean_text(a.get("title"))
        desc = clean_text(a.get("description"))
        if not (title or desc):
            continue
        out.append(
            {
                "title": title or "(no title)",
                "description": desc,
                "published_at": a.get("publishedAt", ""),
                "source": (a.get("source") or {}).get("name", ""),
                "url": a.get("url", ""),
            }
        )
    return out


def dedup_news(
    news: list[dict[str, Any]],
    threshold: float = 0.85,
) -> list[dict[str, Any]]:
    """Drop near-duplicate articles using TF-IDF cosine similarity."""
    if len(news) < 2:
        return news

    corpus = [f"{n['title']} {n['description']}" for n in news]
    matrix = TfidfVectorizer(stop_words="english", min_df=1).fit_transform(corpus)
    sim = cosine_similarity(matrix)

    keep: list[dict[str, Any]] = []
    dropped: set[int] = set()
    for i, item in enumerate(news):
        if i in dropped:
            continue
        keep.append(item)
        for j in range(i + 1, len(news)):
            if j not in dropped and sim[i, j] >= threshold:
                dropped.add(j)
    return keep


def apply_time_decay(
    news: list[dict[str, Any]],
    half_life_days: float = 3.5,
) -> list[dict[str, Any]]:
    """Attach ``weight ∈ (0, 1]`` derived from ``publishedAt`` via half-life decay."""
    now = datetime.now(timezone.utc)
    lam = np.log(2) / half_life_days

    for n in news:
        try:
            pub = pd.to_datetime(n.get("published_at"), utc=True)
            age_days = max(0.0, (now - pub).total_seconds() / 86_400.0)
        except Exception:
            age_days = half_life_days  # fall back to "average freshness"
        n["weight"] = float(np.exp(-lam * age_days))
    return news


# ---------------------------------------------------------- price ----
def _rsi(closes: pd.Series, period: int = 14, min_samples: int = 15) -> float:
    """Return RSI(period) or ``nan`` if fewer than ``min_samples`` data points.

    Uses the strict definition (full ``period`` rolling window required)
    rather than ``min_periods=1`` so the result is meaningful.
    """
    if len(closes) < min_samples:
        return float("nan")
    delta = closes.diff().dropna()
    if delta.empty:
        return float("nan")
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean().iloc[-1]
    avg_loss = loss.rolling(window=period, min_periods=period).mean().iloc[-1]
    if pd.isna(avg_gain) or pd.isna(avg_loss):
        return float("nan")
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return float(100 - 100 / (1 + rs))


def compute_price_features(
    daily_df: pd.DataFrame,
    intraday_df: pd.DataFrame | None = None,
    min_rsi_samples: int = 15,
    min_sma_samples: int = 10,
) -> dict[str, float]:
    """Compute features from **daily** OHLCV (intraday is optional).

    The technical indicators (``pct_1d`` / ``sma20`` / ``rsi14`` / ``atr14``)
    are computed on the **daily** series so the labels actually match the
    timeframe. If ``intraday_df`` is supplied, the live ``close`` and the
    intraday ``day_high`` / ``day_low`` come from it; otherwise they fall
    back to the most recent daily bar.
    """
    df = daily_df.sort_index(ascending=True).copy()
    close = df["close"]

    def pct(idx: int) -> float:
        if len(close) <= idx:
            return float("nan")
        ref = close.iloc[-idx - 1]
        return float((close.iloc[-1] - ref) / ref * 100) if ref else float("nan")

    if len(close) >= min_sma_samples:
        sma20 = float(
            close.rolling(window=20, min_periods=min_sma_samples).mean().iloc[-1]
        )
        ema10 = float(
            close.ewm(span=10, adjust=False, min_periods=min_sma_samples)
            .mean()
            .iloc[-1]
        )
    else:
        sma20 = float("nan")
        ema10 = float("nan")

    rsi14 = _rsi(close, period=14, min_samples=min_rsi_samples)

    if len(df) >= 14:
        atr14 = float(
            (df["high"] - df["low"]).rolling(window=14, min_periods=14).mean().iloc[-1]
        )
    else:
        atr14 = float("nan")

    vol = df["volume"]
    vol_z = float((vol.iloc[-1] - vol.mean()) / (vol.std() + 1e-9))

    # Latest close + intraday range, falling back to daily.
    if intraday_df is not None and not intraday_df.empty:
        i_sorted = intraday_df.sort_index(ascending=True)
        latest_close = float(i_sorted["close"].iloc[-1])
        day_high = float(i_sorted["high"].max())
        day_low = float(i_sorted["low"].min())
    else:
        latest_close = float(close.iloc[-1])
        day_high = float(df["high"].iloc[-1])
        day_low = float(df["low"].iloc[-1])

    return {
        "close": latest_close,
        "pct_1d": pct(1),
        "pct_5d": pct(5),
        "pct_30d": pct(30),
        "sma20": sma20,
        "ema10": ema10,
        "rsi14": rsi14,
        "atr14": atr14,
        "vol_z": vol_z,
        "day_high": day_high,
        "day_low": day_low,
    }


# ------------------------------------------------- aggregation -------
_DEFAULT_IMPACT_WEIGHTS: dict[str, float] = {"low": 0.5, "medium": 1.0, "high": 1.5}


def aggregate_polarity(
    scored_items: list[dict[str, Any]],
    reference_time: pd.Timestamp | None = None,
    half_life_days: float = 3.5,
    impact_weights: dict[str, float] | None = None,
) -> float:
    """Weighted-average polarity with time-decay + impact weighting.

    **Single source of truth** — the live pipeline and the backtest call
    this function so they produce the same number for the same inputs.

    Each item should expose at minimum a ``polarity`` field; optional
    ``impact`` and ``published_at`` participate in weighting.
    """
    if not scored_items:
        return 0.0

    if reference_time is None:
        reference_time = pd.Timestamp.utcnow()
    elif reference_time.tz is None:
        reference_time = reference_time.tz_localize("UTC")

    weights = impact_weights or _DEFAULT_IMPACT_WEIGHTS
    lam = float(np.log(2) / half_life_days)

    weighted_sum = 0.0
    weight_sum = 0.0
    for item in scored_items:
        polarity = float(item.get("polarity", 0.0) or 0.0)
        impact = item.get("impact", "medium") or "medium"

        # Time decay
        published = item.get("published_at")
        try:
            pub_ts = pd.to_datetime(published, utc=True, errors="coerce")
            if pd.isna(pub_ts):
                age_days = half_life_days  # graceful default
            else:
                age_days = max(0.0, (reference_time - pub_ts).total_seconds() / 86_400.0)
        except Exception:
            age_days = half_life_days

        w = float(np.exp(-lam * age_days)) * float(weights.get(impact, 1.0))
        weighted_sum += polarity * w
        weight_sum += w

    return weighted_sum / weight_sum if weight_sum > 0 else 0.0


def stance_from_polarity(polarity: float, threshold: float = 0.15) -> str:
    """Map a polarity value to ``"BUY" | "HOLD" | "SELL"``.

    ``nan`` polarity (e.g. no news available) yields ``"HOLD"``.
    """
    if polarity is None or pd.isna(polarity):
        return "HOLD"
    if polarity > threshold:
        return "BUY"
    if polarity < -threshold:
        return "SELL"
    return "HOLD"

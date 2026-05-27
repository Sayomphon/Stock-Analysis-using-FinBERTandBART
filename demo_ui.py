"""Local UI preview — runs WITHOUT Gemma / API keys / GPU.

This mocks Stage 1-4 outputs so you can preview the look-and-feel of the
text view + the Plotly candlestick (opens in your browser).

    python3 demo_ui.py

It writes `demo_preview.html` next to this file. The chart will auto-open in
your default browser.
"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ──────────────────────────────────────────────────────────── mock data ──
def _mock_stock_df(symbol: str, n: int = 120) -> pd.DataFrame:
    """Random-walk OHLCV that looks plausible for a chart."""
    rng = np.random.default_rng(seed=hash(symbol) % 2**32)
    start = 180.0
    rets = rng.normal(0, 0.4, size=n).cumsum()
    closes = start + rets
    opens = closes + rng.normal(0, 0.2, size=n)
    highs = np.maximum(opens, closes) + np.abs(rng.normal(0, 0.3, size=n))
    lows = np.minimum(opens, closes) - np.abs(rng.normal(0, 0.3, size=n))
    vols = rng.integers(800_000, 2_500_000, size=n)

    end_time = datetime.now()
    times = [end_time - timedelta(minutes=i) for i in range(n)][::-1]

    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
        index=pd.DatetimeIndex(times),
    )


MOCK_PRICE_FEATURES = {
    "close": 184.32, "pct_1d": +1.27, "pct_5d": +3.85, "pct_30d": +8.42,
    "sma20": 181.94, "ema10": 183.61, "rsi14": 62.4, "atr14": 1.85,
    "vol_z": 0.43, "day_high": 185.10, "day_low": 182.05,
}

MOCK_NEWS_SCORES = [
    {"index": 1, "title": "Apple beats Q1 earnings expectations",
     "polarity": 0.78, "impact": "high", "horizon": "mid",
     "key_event": "earnings_beat",
     "rationale": "EPS came in 12% above consensus driven by services revenue."},
    {"index": 2, "title": "iPhone 16 launch sees record pre-orders",
     "polarity": 0.62, "impact": "medium", "horizon": "short",
     "key_event": "product_launch",
     "rationale": "Pre-order volume up 18% YoY in early indicators."},
    {"index": 3, "title": "EU antitrust probe widens to App Store fees",
     "polarity": -0.45, "impact": "medium", "horizon": "long",
     "key_event": "regulatory_risk",
     "rationale": "Potential fines and forced policy changes for Services unit."},
    {"index": 4, "title": "Analyst upgrades AAPL to Buy with $220 target",
     "polarity": 0.55, "impact": "low", "horizon": "mid",
     "key_event": "rating_upgrade",
     "rationale": "Morgan Stanley cites strong AI roadmap and capital return."},
    {"index": 5, "title": "Supply chain disruption reported in Vietnam factory",
     "polarity": -0.30, "impact": "low", "horizon": "short",
     "key_event": "supply_chain",
     "rationale": "Minor delay flagged but no impact on quarterly guidance."},
]

MOCK_ADVICE = {
    "aggregate_sentiment": 0.42,
    "stance": "BUY",
    "confidence": 0.71,
    "reasoning": (
        "Strong fundamentals + positive earnings surprise outweigh regulatory "
        "overhang. Technicals (RSI 62, above SMA20) support continued momentum "
        "without being overbought. News flow is net-positive on a weighted basis."
    ),
    "key_risks": [
        "EU antitrust ruling could compress Services margin",
        "China demand softness in Q2",
    ],
    "catalysts": [
        "Strong iPhone 16 pre-order momentum",
        "AI feature rollout in next iOS release",
        "Capital return programme expansion",
    ],
    "suggested_horizon": "1w",
}


# ──────────────────────────────────────────────────────────── renderers ──
def render_advice_text(symbol: str) -> str:
    a, pf = MOCK_ADVICE, MOCK_PRICE_FEATURES
    bar = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}.get(a["stance"], "⚪")
    risks = "\n".join(f"  • {r}" for r in a["key_risks"])
    catalysts = "\n".join(f"  • {c}" for c in a["catalysts"])
    return f"""
{bar} {symbol} — {a['stance']} (confidence {a['confidence']:.0%})
Price: ${pf['close']:.2f} | 1d {pf['pct_1d']:+.2f}% | 5d {pf['pct_5d']:+.2f}% | RSI14 {pf['rsi14']:.1f}
Aggregate sentiment: {a['aggregate_sentiment']:+.2f}

Reasoning:
{a['reasoning']}

Key risks:
{risks}

Catalysts:
{catalysts}

Suggested horizon: {a['suggested_horizon']}
""".rstrip()


def render_news_table() -> str:
    lines = ["", "Per-news sentiment:", "-" * 72]
    for n in MOCK_NEWS_SCORES:
        pol = n["polarity"]
        arrow = "▲" if pol > 0.15 else "▼" if pol < -0.15 else "▬"
        lines.append(f"{arrow} [{n['impact']:>6}] pol={pol:+.2f}  {n['title'][:60]}")
        lines.append(f"           {n['rationale'][:90]}")
    return "\n".join(lines)


def render_dashboard(symbol: str, df: pd.DataFrame) -> go.Figure:
    """Combined candlestick + sentiment bar + summary card in one Plotly figure."""
    pol_values = [n["polarity"] for n in MOCK_NEWS_SCORES]
    pol_titles = [n["title"][:35] for n in MOCK_NEWS_SCORES]
    pol_colors = ["#26a69a" if p > 0 else "#ef5350" for p in pol_values]

    fig = make_subplots(
        rows=2, cols=2,
        column_widths=[0.65, 0.35],
        row_heights=[0.6, 0.4],
        specs=[
            [{"type": "candlestick", "rowspan": 2}, {"type": "table"}],
            [None,                                  {"type": "bar"}],
        ],
        subplot_titles=(f"{symbol} — Intraday OHLCV (mock)", "Summary", "Per-news sentiment"),
        horizontal_spacing=0.05,
        vertical_spacing=0.12,
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["open"], high=df["high"],
            low=df["low"], close=df["close"], name="OHLCV",
            increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
        ),
        row=1, col=1,
    )

    # Summary table
    a = MOCK_ADVICE
    pf = MOCK_PRICE_FEATURES
    stance_color = {"BUY": "#26a69a", "HOLD": "#ffb74d", "SELL": "#ef5350"}[a["stance"]]
    fig.add_trace(
        go.Table(
            header=dict(
                values=["<b>Metric</b>", "<b>Value</b>"],
                fill_color="#1f1f1f", font=dict(color="white", size=12),
                align="left",
            ),
            cells=dict(
                values=[
                    ["Stance", "Confidence", "Aggregate", "Price", "1d %", "5d %", "RSI14", "Horizon"],
                    [
                        f"<b>{a['stance']}</b>",
                        f"{a['confidence']:.0%}",
                        f"{a['aggregate_sentiment']:+.2f}",
                        f"${pf['close']:.2f}",
                        f"{pf['pct_1d']:+.2f}%",
                        f"{pf['pct_5d']:+.2f}%",
                        f"{pf['rsi14']:.1f}",
                        a["suggested_horizon"],
                    ],
                ],
                fill_color=[["#2a2a2a"] * 8,
                            [stance_color] + ["#2a2a2a"] * 7],
                font=dict(color="white", size=11),
                align="left", height=28,
            ),
        ),
        row=1, col=2,
    )

    # Per-news bar
    fig.add_trace(
        go.Bar(
            x=pol_values, y=pol_titles, orientation="h",
            marker_color=pol_colors, name="Polarity",
            hovertemplate="%{y}<br>polarity=%{x:.2f}<extra></extra>",
        ),
        row=2, col=2,
    )
    fig.update_xaxes(range=[-1, 1], row=2, col=2)

    fig.update_layout(
        template="plotly_dark",
        title=dict(
            text=f"📊 Stock Analysis Dashboard — {symbol}  (Gemma 4 / 4-bit · DEMO)",
            x=0.5, font=dict(size=18),
        ),
        showlegend=False,
        height=720,
        margin=dict(l=40, r=40, t=90, b=40),
    )
    fig.update_xaxes(rangeslider_visible=False, row=1, col=1)

    return fig


# ────────────────────────────────────────────────────────────── main ────
def main() -> int:
    symbol = sys.argv[1].upper() if len(sys.argv) > 1 else "AAPL"

    print(render_advice_text(symbol))
    print(render_news_table())

    df = _mock_stock_df(symbol)
    fig = render_dashboard(symbol, df)

    out = Path(__file__).parent / "demo_preview.html"
    fig.write_html(str(out), auto_open=True)
    print(f"\n🌐 Dashboard saved → {out}  (opened in your browser)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

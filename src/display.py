"""Stage 5 — rendering helpers.

Plain-text renderers for stdout / Jupyter, plus Plotly figures used by both
the CLI (``--show-chart``) and the Gradio web app (``webapp.py``).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

if TYPE_CHECKING:  # avoid the import cost at module load
    from src.backtest import BacktestResult
    from src.pipeline import AnalysisResult


# ----------------------------------------------------- text views ----
def render_advice_text(result: "AnalysisResult") -> str:
    a = result.advice
    pf = result.price_features
    stance = a.get("stance", "?")
    conf = float(a.get("confidence", 0.0) or 0.0)
    bar = {"BUY": "🟢", "SELL": "🔴", "HOLD": "🟡"}.get(stance, "⚪")
    debate_tag = "  [Bull vs Bear debate]" if result.debate_mode else ""

    risks = "\n".join(f"  • {r}" for r in a.get("key_risks", []) or [])
    catalysts = "\n".join(f"  • {c}" for c in a.get("catalysts", []) or [])

    winning = a.get("winning_side")
    debate_block = ""
    if winning:
        debate_block = (
            f"\nDebate winner: {winning}\n"
            f"  🐂 Strongest BULL: {a.get('strongest_bull_point', '?')}\n"
            f"  🐻 Strongest BEAR: {a.get('strongest_bear_point', '?')}\n"
        )

    return f"""
{bar} {result.symbol} — {stance} (confidence {conf:.0%}){debate_tag}
Price: ${pf['close']:.2f} | 1d {pf['pct_1d']:+.2f}% | 5d {pf['pct_5d']:+.2f}% | RSI14 {pf['rsi14']:.1f}
Aggregate sentiment: {a.get('aggregate_sentiment', 0.0):+.2f}
{debate_block}
Reasoning:
{a.get('reasoning', '(no reasoning)')}

Key risks:
{risks or '  • (none reported)'}

Catalysts:
{catalysts or '  • (none reported)'}

Suggested horizon: {a.get('suggested_horizon', '?')}
""".rstrip()


def render_debate_transcript(result: "AnalysisResult") -> str:
    """Full Bull and Bear transcripts (only meaningful in debate mode)."""
    if not result.debate_mode:
        return "(synthesis mode — no debate transcript)"
    a = result.advice
    bull = a.get("bull_case", "(missing)").strip()
    bear = a.get("bear_case", "(missing)").strip()
    return (
        "═══════ 🐂 BULL CASE ═══════\n"
        f"{bull}\n\n"
        "═══════ 🐻 BEAR CASE ═══════\n"
        f"{bear}"
    )


def render_news_table(news_scores: list[dict[str, Any]]) -> str:
    if not news_scores:
        return "(no news scored)"
    lines = ["", "Per-news sentiment:", "-" * 72]
    for n in news_scores:
        pol = float(n.get("polarity", 0.0) or 0.0)
        arrow = "▲" if pol > 0.15 else "▼" if pol < -0.15 else "▬"
        title = (n.get("title", "") or "")[:60]
        impact = (n.get("impact", "?") or "?").rjust(6)
        lines.append(f"{arrow} [{impact}] pol={pol:+.2f}  {title}")
        rationale = (n.get("rationale", "") or "")[:90]
        if rationale:
            lines.append(f"           {rationale}")
    return "\n".join(lines)


def render_backtest_text(bt: "BacktestResult") -> str:
    m = bt.metrics
    if not m:
        return "(empty backtest)"
    cum_pct = m["cumulative_return"] * 100
    return f"""
📊 Backtest — {bt.symbol}
  Days replayed       : {int(m['n_days'])}
  Days traded         : {int(m['n_traded'])}
  Hit rate            : {m['hit_rate']:.1%}
  Avg daily return    : {m['avg_return_per_day']*100:+.2f}%
  Cumulative return   : {cum_pct:+.2f}%
  Annualised Sharpe   : {m['annualized_sharpe']:+.2f}
  Max drawdown        : {m['max_drawdown']*100:+.2f}%
""".rstrip()


# ---------------------------------------------------- plotly chart ---
def render_candlestick(stock_df, symbol: str) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Candlestick(
                x=stock_df.index,
                open=stock_df["open"],
                high=stock_df["high"],
                low=stock_df["low"],
                close=stock_df["close"],
            )
        ]
    )
    fig.update_layout(
        title=f"Stock Price — {symbol}",
        yaxis_title="Price (USD)",
        xaxis_title="Time",
        template="plotly_dark",
        height=500,
    )
    return fig


def render_backtest_equity_chart(bt: "BacktestResult") -> go.Figure:
    """Equity curve + per-day return bars."""
    if bt.equity_curve is None or bt.equity_curve.empty:
        return go.Figure()

    returns = [d.position_return for d in bt.days]
    colors = ["#26a69a" if r > 0 else "#ef5350" if r < 0 else "#666" for r in returns]

    fig = make_subplots(
        rows=2, cols=1, row_heights=[0.65, 0.35], shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=("Equity curve (1 = starting capital)", "Per-day position return"),
    )
    fig.add_trace(
        go.Scatter(
            x=bt.equity_curve.index, y=bt.equity_curve.values,
            mode="lines+markers", line=dict(color="#42a5f5", width=2),
            fill="tozeroy", fillcolor="rgba(66,165,245,0.15)",
            name="Equity",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Bar(
            x=[d.date for d in bt.days],
            y=[r * 100 for r in returns],
            marker_color=colors,
            name="Return (%)",
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f}%<extra></extra>",
        ),
        row=2, col=1,
    )
    fig.update_layout(
        template="plotly_dark",
        title=f"📊 Backtest — {bt.symbol}",
        showlegend=False,
        height=600,
        margin=dict(l=40, r=40, t=80, b=40),
    )
    fig.update_yaxes(title_text="Equity multiple", row=1, col=1)
    fig.update_yaxes(title_text="Return %", row=2, col=1)
    return fig


# ---------------------------------------------- Colab widget UI ------
def launch_widget_ui() -> None:
    """Convenience: drop an interactive form into the current notebook cell."""
    import ipywidgets as widgets
    from IPython.display import HTML, clear_output, display

    from src.pipeline import analyze

    symbol_w = widgets.Text(value="AAPL", description="Symbol:")
    horizon_w = widgets.Dropdown(
        options=["1d", "1w", "1m"], value="1w", description="Horizon:"
    )
    debate_w = widgets.Checkbox(value=True, description="Bull vs Bear debate")
    button = widgets.Button(description="Analyze", button_style="success")
    output = widgets.Output()

    def _on_click(_btn: Any) -> None:
        with output:
            clear_output()
            symbol = symbol_w.value.strip().upper()
            if not symbol:
                print("Please enter a symbol.")
                return
            try:
                result = analyze(
                    symbol, horizon=horizon_w.value, use_debate=debate_w.value
                )
            except Exception as err:  # pragma: no cover — runtime errors only
                print(f"❌ {type(err).__name__}: {err}")
                return

            display(HTML(f"<pre>{render_advice_text(result)}</pre>"))
            if debate_w.value:
                display(HTML(f"<pre>{render_debate_transcript(result)}</pre>"))
            display(HTML(f"<pre>{render_news_table(result.news_scores)}</pre>"))
            render_candlestick(result.stock_df, symbol).show()

    button.on_click(_on_click)
    display(symbol_w, horizon_w, debate_w, button, output)

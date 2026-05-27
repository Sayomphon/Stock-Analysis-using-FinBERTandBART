"""Command-line entry point for the Gemma-powered stock analyser.

Subcommands
-----------
analyze    — run the live pipeline for a single symbol
backtest   — replay the pipeline against historical price moves

Examples
--------
    python main.py analyze AAPL
    python main.py analyze TSLA --horizon 1m --no-debate
    python main.py analyze NVDA --json
    python main.py analyze MSFT --show-chart

    python main.py backtest AAPL --days 21
    python main.py backtest NVDA --days 14 --json
"""
from __future__ import annotations

import argparse
import json
import sys

from src.backtest import backtest
from src.display import (
    render_advice_text,
    render_backtest_equity_chart,
    render_backtest_text,
    render_candlestick,
    render_debate_transcript,
    render_news_table,
)
from src.pipeline import analyze


# --------------------------------------------------- analyze --------
def _cmd_analyze(args: argparse.Namespace) -> int:
    result = analyze(
        args.symbol.upper(),
        horizon=args.horizon,
        use_debate=not args.no_debate,
    )

    if args.json:
        json.dump(
            {
                "symbol": result.symbol,
                "horizon": result.horizon,
                "debate_mode": result.debate_mode,
                "price_features": result.price_features,
                "news_scores": result.news_scores,
                "advice": result.advice,
            },
            sys.stdout,
            indent=2,
            ensure_ascii=False,
        )
        sys.stdout.write("\n")
        return 0

    print(render_advice_text(result))
    if result.debate_mode:
        print()
        print(render_debate_transcript(result))
    print(render_news_table(result.news_scores))

    if args.show_chart:
        render_candlestick(result.stock_df, result.symbol).show()

    return 0


# --------------------------------------------------- backtest -------
def _cmd_backtest(args: argparse.Namespace) -> int:
    result = backtest(args.symbol.upper(), backtest_days=args.days)

    if args.json:
        json.dump(
            {
                "symbol": result.symbol,
                "metrics": result.metrics,
                "days": [
                    {
                        "date": d.date.strftime("%Y-%m-%d"),
                        "n_news": d.n_news,
                        "aggregate_polarity": d.aggregate_polarity,
                        "predicted_stance": d.predicted_stance,
                        "next_day_return_pct": d.next_day_return_pct,
                        "position_return": d.position_return,
                        "hit": d.hit,
                    }
                    for d in result.days
                ],
            },
            sys.stdout,
            indent=2,
            ensure_ascii=False,
        )
        sys.stdout.write("\n")
        return 0

    print(render_backtest_text(result))
    print()
    print(f"{'Date':<12} {'#News':>6} {'Pol':>7} {'Stance':>6} {'Next %':>9}  Hit")
    print("-" * 50)
    for d in result.days:
        hit = "✅" if d.hit else ("⚪" if d.predicted_stance == "HOLD" else "❌")
        print(
            f"{d.date.strftime('%Y-%m-%d'):<12} {d.n_news:>6} "
            f"{d.aggregate_polarity:>+7.2f} {d.predicted_stance:>6} "
            f"{d.next_day_return_pct:>+8.2f}%  {hit}"
        )

    if args.show_chart:
        render_backtest_equity_chart(result).show()

    return 0


# ------------------------------------------------- CLI wiring -------
def main() -> int:
    parser = argparse.ArgumentParser(
        prog="stock-analysis",
        description="Stock analysis with Gemma 4 (4-bit, multi-agent).",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    # analyze --------------------------------------------------------
    p_analyze = sub.add_parser("analyze", help="Live pipeline on a single symbol.")
    p_analyze.add_argument("symbol", help="Ticker, e.g. AAPL")
    p_analyze.add_argument(
        "--horizon", default="1w", choices=["1d", "1w", "1m"],
        help="Investment horizon hint (default: 1w).",
    )
    p_analyze.add_argument(
        "--no-debate", action="store_true",
        help="Disable Bull/Bear debate and use single-call synthesis instead.",
    )
    p_analyze.add_argument("--show-chart", action="store_true", help="Open Plotly chart.")
    p_analyze.add_argument("--json", action="store_true", help="Emit JSON instead of text.")
    p_analyze.set_defaults(func=_cmd_analyze)

    # backtest -------------------------------------------------------
    p_bt = sub.add_parser("backtest", help="Replay the pipeline on past data.")
    p_bt.add_argument("symbol", help="Ticker, e.g. AAPL")
    p_bt.add_argument(
        "--days", type=int, default=21,
        help="Number of trading days to backtest (default: 21).",
    )
    p_bt.add_argument("--show-chart", action="store_true", help="Open equity-curve chart.")
    p_bt.add_argument("--json", action="store_true", help="Emit JSON instead of text.")
    p_bt.set_defaults(func=_cmd_backtest)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

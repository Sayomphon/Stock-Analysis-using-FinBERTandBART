# Stock Analysis — Gemma 4 Edition

Refactored from the original FinBERT + BART notebook into a small Python
package that runs entirely on a single Google Colab GPU using **Gemma 4 with
4-bit (NF4) quantization**, multi-agent Bull-vs-Bear reasoning, and a
backtest that uses the *same* deterministic signal as the live pipeline.

> **Status:** Phase 1 complete · 65 tests passing in ~1.3 s · all Critical
> and Major review findings resolved (see [CODE_REVIEW.md](CODE_REVIEW.md)).

---

## Phase 1 features — "Make it credible"

| Feature | Module | Why it matters |
|---------|--------|----------------|
| 🗣️ **Multi-agent Bull vs Bear debate** | `src/agents.py` | Two Gemma calls argue opposite sides; a third judges. Surfaces both upside and downside, reduces overconfidence. |
| ⏮️ **Backtesting framework** | `src/backtest.py` | Replays the pipeline over the past ~21 trading days and reports hit rate / Sharpe / max drawdown — you can finally *measure* the system. |
| 🌐 **Gradio web UI** | `webapp.py` | One command (`python webapp.py`) → public `*.gradio.live` link valid 72 h. Tabs for live analysis + backtesting. |
| ⚖️ **Deterministic aggregation** | `src/preprocessing.py` | A single `aggregate_polarity()` function is used by *both* live and backtest paths so the two are numerically consistent. |
| 🧪 **Mock-based integration tests** | `tests/` | 65 tests, no GPU / no API keys required — runs offline in <2 s. |

---

## Pipeline

```
INPUT (symbol, horizon)
   │
   ├─► Stage 1  Data collection         (Alpha Vantage daily + intraday + News API)
   ├─► Stage 2  Pre-processing          (clean • TF-IDF dedup • time-decay
   │                                     • price features on DAILY series:
   │                                     SMA/EMA/RSI/ATR/pct_1d/pct_5d/pct_30d)
   ├─► Stage 3  Per-news scoring        (Gemma 4 → JSON list, index-aligned)
   ├─►          Aggregation             (preprocessing.aggregate_polarity
   │                                     — single source of truth)
   ├─► Stage 4  Synthesis & advice
   │   │
   │   ├─► (default) src/agents.py      Bull → Bear → Judge debate
   │   └─► (--no-debate)  src/stages.py single-call synthesize
   │
   └─► Stage 5  Presentation            (stdout • Plotly • Gradio)
```

The same Gemma instance is reused across every stage (loaded once via
`functools.lru_cache`), so the cost is one model load per Python session.

---

## Project layout

```
.
├── main.py                  ← CLI: `analyze` and `backtest` subcommands
├── webapp.py                ← Gradio app (analyze + backtest tabs)
├── demo_ui.py               ← Mock-data Plotly preview (no GPU / no keys needed)
├── config.py                ← env-driven settings
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
├── README.md                ← this file
├── CODE_REVIEW.md           ← Phase 1 review (all Critical/Major resolved)
├── src/
│   ├── apis.py              ← Stage 1: Alpha Vantage (daily + intraday) + News API
│   ├── preprocessing.py     ← Stage 2: cleaning, dedup, time-decay, features,
│   │                          aggregate_polarity, stance_from_polarity
│   ├── gemma.py             ← Gemma 4 loader (4-bit, eager attn) + generate_json
│   ├── stages.py            ← Stage 3 + (alt) single-call Stage 4
│   ├── agents.py            ← (default) Bull / Bear / Judge debate
│   ├── backtest.py          ← Replays the pipeline on past data
│   ├── pipeline.py          ← Orchestrator → AnalysisResult
│   └── display.py           ← Text / Plotly / ipywidgets renderers
└── tests/
    ├── conftest.py          ← Mocks for Alpha Vantage + NewsAPI + Gemma
    ├── test_preprocessing.py
    ├── test_gemma.py
    ├── test_pipeline.py
    ├── test_backtest.py
    └── test_webapp.py
```

---

## Setup (Google Colab via VSCode extension)

1. **Open the project in VSCode** and connect to a Colab runtime.
   Pick **Runtime → Change runtime type → GPU** (T4 / L4 / A100).
2. **Install requirements** on the Colab runtime:
   ```bash
   pip install -q -r requirements.txt
   ```
3. **Create `.env`** next to `main.py` (copy from `.env.example`):
   ```bash
   cp .env.example .env
   ```
   Fill in:
   * `ALPHA_VANTAGE_KEY`
   * `NEWS_API_KEY`
   * `HF_TOKEN` *(also accept the Gemma licence on Hugging Face)*
   * `GEMMA_MODEL_ID` *(optional override, e.g. `google/gemma-4-4b-it`)*
   * `GEMMA_ATTN_IMPL` *(optional, default `eager`)*

---

## Usage

### CLI

```bash
# Live analysis with Bull vs Bear debate (default)
python main.py analyze AAPL

# Same but force single-call synthesis (faster, less depth)
python main.py analyze AAPL --no-debate

# Open the Plotly candlestick after analysis
python main.py analyze TSLA --show-chart

# Machine-readable output
python main.py analyze NVDA --json

# Backtest the last 21 trading days (capped at 22 by the News API free tier)
python main.py backtest AAPL --days 21 --show-chart

# Backtest with JSON output (for piping into another script)
python main.py backtest NVDA --json > nvda_backtest.json
```

### Web UI (Gradio)

```bash
python webapp.py
```

This prints a `*.gradio.live` link (valid 72 h) you can open on any device.
The UI has two tabs:

* **Analyze** — symbol, horizon, debate on/off → stance + Bull case + Bear
  case + per-news table + Plotly candlestick.
* **Backtest** — symbol + days slider (7–22) → metrics table + equity curve
  + per-day decision log.

A concurrency queue (`max_size=8`) is enabled so a second user clicking
"Analyze" while Gemma is busy gets queued instead of timing out.

### Inside a Colab notebook cell

```python
from src.display import launch_widget_ui
launch_widget_ui()         # ipywidgets form: symbol + horizon + debate toggle
```

…or programmatically:

```python
from src.pipeline import analyze
from src.backtest import backtest
from src.display import render_advice_text, render_backtest_text

result = analyze("AAPL", horizon="1w")
print(render_advice_text(result))

bt = backtest("AAPL", backtest_days=21)
print(render_backtest_text(bt))
```

---

## Local preview without a GPU (Mac/Windows/Linux)

`demo_ui.py` ships a self-contained Plotly preview with mock data so you can
inspect the look-and-feel of the dashboard without a GPU or API keys:

```bash
pip install plotly pandas numpy
python demo_ui.py AAPL          # opens demo_preview.html in your browser
```

---

## Tests

```bash
# Install dev dependencies (pytest + everything in requirements.txt)
pip install -r requirements-dev.txt

# Run the whole suite
pytest

# Run a single file or filter by name
pytest tests/test_preprocessing.py -v
pytest -k "aggregate_polarity"
```

The suite uses `monkeypatch` fixtures (`autouse=True` in
[tests/conftest.py](tests/conftest.py)) to stub the Alpha Vantage API,
News API, and the Gemma model — every test runs **offline** with no GPU and
no API keys.

---

## Backtest interpretation

| Metric | Meaning |
|--------|---------|
| `hit_rate` | Of days where the pipeline took a position (BUY or SELL), what fraction matched the next-day direction. |
| `cumulative_return` | What 1 unit of capital would have grown to over the period if you followed every signal (long on BUY, short on SELL, flat on HOLD). |
| `annualised_sharpe` | Daily mean / daily std × √252. >1 is decent, >2 is rare. |
| `max_drawdown` | Worst peak-to-trough loss along the equity curve. |

Caveats:

* The free News API tier only exposes ~30 days of history. `--days` is
  hard-capped at **22** trading days (= 30 − 7 lookback − 1 next-day).
  Passing a larger value prints a warning and silently caps.
* No transaction costs are modelled. Real trading would subtract spread + fees.
* Sample size is small — treat as a sanity check, not statistical proof.
* **Same aggregation as live.** `backtest` and `analyze` both call
  `preprocessing.aggregate_polarity()`, so a number you see in the
  backtest is exactly what the live system would compute on the same news.

---

## Configuration knobs

All thresholds, weights, and window sizes are exposed in
[config.py](config.py) under `PipelineConfig`:

| Knob | Default | Purpose |
|------|---------|---------|
| `stance_threshold` | 0.15 | min `|polarity|` to deviate from HOLD |
| `impact_weights` | `{low:0.5, medium:1.0, high:1.5}` | per-news weighting |
| `time_decay_half_life_days` | 3.5 | sentiment half-life |
| `news_top_k` | 10 | max news fed to Gemma |
| `news_dedup_threshold` | 0.85 | TF-IDF cosine for dedup |
| `intraday_outputsize` | `"compact"` | 100 vs 11 700 bars |
| `daily_outputsize` | `"compact"` | 100 daily bars |
| `min_rsi_samples` | 15 | strict RSI window |
| `max_backtest_days` | 22 | News API free-tier safe cap |

---

## VRAM expectations (4-bit NF4)

| Gemma 4 size | ≈ VRAM | Fits on Colab |
|--------------|--------|---------------|
| 4B           | 2.5 GB | T4 ✅ |
| 12B (default)| 7 GB   | T4 ✅ |
| 27B          | 15 GB  | A100 ✅ (L4 marginal) |

Override the default via env var:
```bash
export GEMMA_MODEL_ID=google/gemma-4-4b-it
```

> ⚠️ Verify the exact Hugging Face id for Gemma 4 on the model card and
> update `GEMMA_MODEL_ID` (or `config.py`) accordingly.

---

## What was removed from the original

| Removed | Why |
|---------|-----|
| FinBERT (`yiyanghkust/finbert-tone`) | Gemma 4 covers per-news polarity + nuance |
| BART (`facebook/bart-large-cnn`) | Gemma 4 handles summary + advice |
| Sentence-BERT embeddings (`get_embeddings`) | Was dead code; dedup now via TF-IDF |
| Fine-tuning on IMDB | Domain mismatch + Colab Pro not suited |
| Two parallel UI handlers (before/after) | Collapsed into one |
| `Model explanation/` (28 .md) | Coverage already lives in module docstrings |
| Tutorial PNG screenshots | Out-of-date with the new UI |

---

## Roadmap

**Phase 1 — "Make it credible"** ← *complete*
- [x] Multi-agent Bull vs Bear debate
- [x] Backtesting framework
- [x] Gradio web UI
- [x] Unified live/backtest aggregation
- [x] Mock-based integration tests
- [x] All Critical + Major review findings resolved

**Phase 2 — "Make it smarter"** ← *next*
- [ ] RAG over historical news + past predictions (BGE-M3 + FAISS)
- [ ] Time-series forecast (Chronos / TimesFM)
- [ ] Reddit + WSB sentiment (PRAW)
- [ ] SEC filings ingest (EDGAR)

**Phase 3 — "Make it production"**
- [ ] Watchlist + scheduled Telegram alerts
- [ ] PDF report export
- [ ] Earnings call audio (Whisper)
- [ ] Portfolio optimiser (PyPortfolioOpt)

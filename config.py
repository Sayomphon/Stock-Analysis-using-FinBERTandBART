"""Centralised configuration for the Stock Analysis pipeline.

All knobs are exposed via env vars (read from a `.env` file if present) so the
same code runs the same way locally and on Google Colab.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------- API ----
@dataclass
class APIConfig:
    alpha_vantage_key: str = os.getenv("ALPHA_VANTAGE_KEY", "")
    news_api_key: str = os.getenv("NEWS_API_KEY", "")
    hf_token: Optional[str] = os.getenv("HF_TOKEN") or None


# --------------------------------------------------------------- Model ---
@dataclass
class ModelConfig:
    # ⚠️ Verify the exact Gemma 4 model id on Hugging Face before running.
    # Candidates (depending on which size your Colab GPU can hold):
    #   - "google/gemma-4-4b-it"   (≈ 2.5 GB VRAM @ 4-bit)
    #   - "google/gemma-4-12b-it"  (≈ 7   GB VRAM @ 4-bit)
    #   - "google/gemma-4-27b-it"  (≈ 15  GB VRAM @ 4-bit)
    model_id: str = os.getenv("GEMMA_MODEL_ID", "google/gemma-4-12b-it")

    use_4bit: bool = True
    # "eager" is the safest cross-version default for Gemma; bump to
    # "flash_attention_2" if flash-attn is installed and your GPU supports it.
    attn_implementation: str = os.getenv("GEMMA_ATTN_IMPL", "eager")
    max_new_tokens_scoring: int = 1024
    max_new_tokens_synthesis: int = 768


# -------------------------------------------------------- Pipeline cfg ---
@dataclass
class PipelineConfig:
    # ---- news handling ----
    news_top_k: int = 10
    news_dedup_threshold: float = 0.85
    news_lookback_days: int = 7
    time_decay_half_life_days: float = 3.5

    # ---- aggregation (unified between live + backtest) ----
    stance_threshold: float = 0.15
    impact_weights: dict[str, float] = field(
        default_factory=lambda: {"low": 0.5, "medium": 1.0, "high": 1.5}
    )

    # ---- price data ----
    intraday_outputsize: str = "compact"   # 100 most-recent bars (avoid 11k-bar payload)
    daily_outputsize: str = "compact"      # 100 most-recent daily bars
    intraday_chart_max_bars: int = 200
    min_rsi_samples: int = 15              # require ~1 full RSI window before computing
    min_sma_samples: int = 10

    # ---- backtest ----
    # NewsAPI free tier exposes ~30 days. We need 7-day lookback per simulated
    # day, so the maximum safe backtest window is 30 − 7 − 1 = 22 trading days.
    max_backtest_days: int = 22


# ------------------------------------------------------------ root cfg --
@dataclass
class Settings:
    api: APIConfig = field(default_factory=APIConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


settings = Settings()

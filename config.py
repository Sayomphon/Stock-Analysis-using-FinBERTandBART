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
    news_api_key: str = os.getenv("NEWS_API_KEY", "")
    hf_token: Optional[str] = os.getenv("HF_TOKEN") or None


# ----------------------------------------------------------- LLM backend -
@dataclass
class LLMConfig:
    """Which engine answers the prompts. See :mod:`src.llm`.

    * ``"hf"``     — local open-weight model via HuggingFace transformers.
                     Needs a CUDA GPU. See :class:`ModelConfig`.
    * ``"ollama"`` — local Ollama server accessed through its REST API.
    """
    backend: str = os.getenv("LLM_BACKEND", "hf")

    # ---- Ollama settings (used when backend == "ollama") ----
    ollama_base_url: str = os.getenv(
        "OLLAMA_BASE_URL", "http://localhost:11434"
    )
    ollama_model: str = os.getenv("OLLAMA_MODEL", "gemma4:12b")
    # Local inference can be slow on the first request while the model loads.
    ollama_timeout: int = int(os.getenv("OLLAMA_TIMEOUT", "600"))
    # Keep the default context modest to limit KV-cache memory usage.
    ollama_num_ctx: int = int(os.getenv("OLLAMA_NUM_CTX", "8192"))
    ollama_keep_alive: str = os.getenv("OLLAMA_KEEP_ALIVE", "10m")
    ollama_think: bool = os.getenv("OLLAMA_THINK", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


# --------------------------------------------------------------- Model ---
@dataclass
class ModelConfig:
    """Local HuggingFace model (used when ``LLM_BACKEND=hf``).

    Works with any instruction-tuned causal LM that ships a chat template.
    ⚠️ Verify the exact model id on Hugging Face before running. Candidates
    (VRAM is the rough 4-bit footprint):
      - "google/gemma-4-4b-it"   (≈ 2.5 GB)
      - "google/gemma-4-12b-it"  (≈ 7   GB)
      - "google/gemma-4-27b-it"  (≈ 15  GB)
      - "microsoft/phi-4"        (≈ 9   GB, 14B params)
      - "Qwen/Qwen2.5-14B-Instruct" (≈ 9 GB)
    """
    # ``GEMMA_MODEL_ID`` is still honoured for backward compatibility.
    model_id: str = (
        os.getenv("MODEL_ID")
        or os.getenv("GEMMA_MODEL_ID")
        or "google/gemma-4-12b-it"
    )

    use_4bit: bool = True
    # "eager" is the safest cross-version default; bump to "flash_attention_2"
    # if flash-attn is installed and your GPU supports it.
    attn_implementation: str = os.getenv("GEMMA_ATTN_IMPL", "eager")
    # Ten scored news items can exceed 1,024 tokens on 12B models even with a
    # compact schema, which leaves the JSON array truncated mid-object.
    max_new_tokens_scoring: int = int(
        os.getenv("MAX_NEW_TOKENS_SCORING", "2048")
    )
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
    yfinance_daily_period: str = os.getenv("YFINANCE_DAILY_PERIOD", "6mo")
    yfinance_intraday_period: str = os.getenv("YFINANCE_INTRADAY_PERIOD", "5d")
    yfinance_intraday_interval: str = os.getenv(
        "YFINANCE_INTRADAY_INTERVAL", "5m"
    )
    yfinance_timeout_seconds: int = int(os.getenv("YFINANCE_TIMEOUT", "30"))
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
    llm: LLMConfig = field(default_factory=LLMConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


settings = Settings()

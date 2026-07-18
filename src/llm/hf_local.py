"""Local open-weight backend — HuggingFace transformers, 4-bit quantized.

Works with any instruction-tuned causal LM that ships a chat template:
Gemma 4, Phi-4, Qwen2.5, Llama 3, Mistral, ... — just point
``settings.model.model_id`` (env ``MODEL_ID``) at the repo you want.

Heavy ML dependencies (``torch`` / ``transformers``) are imported lazily so
this module — and the package — can be imported on machines without the ML
stack (useful for running the integration tests on a laptop without CUDA).

Public surface
--------------
* ``load_model()``     — returns (tokenizer, model). Cached.
* ``generate(prompt)`` — plain text completion (greedy / deterministic).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from config import settings


# ----------------------------------------------------- model -------
@lru_cache(maxsize=1)
def load_model() -> tuple[Any, Any]:
    """Download (if needed) and load the model with 4-bit NF4 quantization."""
    # Lazy imports — only required when actually loading the model.
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not available. On Colab open Runtime > Change runtime "
            "type and select a GPU (T4 / L4 / A100). To run without a GPU, set "
            "LLM_BACKEND=ollama and start a local Ollama server instead."
        )

    cfg = settings.model
    bnb_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        if cfg.use_4bit
        else None
    )

    print(
        f"⏳ Loading {cfg.model_id} (4-bit={cfg.use_4bit}, "
        f"attn={cfg.attn_implementation}) ..."
    )
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model_id,
        token=settings.api.hf_token,
    )
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation=cfg.attn_implementation,
        token=settings.api.hf_token,
    )
    model.eval()

    used_gb = torch.cuda.memory_allocated() / 1e9
    print(f"✅ Loaded. VRAM allocated ≈ {used_gb:.1f} GB")
    return tokenizer, model


# --------------------------------------------------- generation ----
def generate(prompt: str, max_new_tokens: int = 512) -> str:
    """Single-turn completion. Deterministic (greedy) by default."""
    import torch  # lazy

    tokenizer, model = load_model()

    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(chat, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

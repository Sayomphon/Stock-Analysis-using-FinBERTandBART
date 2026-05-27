"""Gemma 4 client — 4-bit quantized, optimised for a single Colab GPU.

Heavy ML dependencies (``torch`` / ``transformers``) are imported lazily so
this module can be imported on machines without the ML stack — useful for
running the integration tests on a laptop without CUDA.

Public surface
--------------
* ``load_model()``        — returns (tokenizer, model). Cached.
* ``generate(prompt)``    — plain text completion.
* ``generate_json(prompt)`` — completion that is parsed as JSON (one retry
                              on a malformed reply).
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from config import settings


# ------------------------------------------------------ helpers ------
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.MULTILINE)


def _extract_json(text: str) -> Any:
    """Pull the first JSON object/array out of ``text`` and parse it.

    Uses :py:meth:`json.JSONDecoder.raw_decode` so trailing prose after the
    JSON block (a common LLM behaviour — "...let me know if you need more!")
    does not cause a parse error.
    """
    fenced = _JSON_FENCE_RE.search(text)
    if fenced:
        # raw_decode also handles fenced blocks with stray whitespace/newlines.
        body = fenced.group(1).strip()
        return json.JSONDecoder().raw_decode(body)[0]

    candidates = [pos for pos in (text.find("["), text.find("{")) if pos != -1]
    if not candidates:
        raise ValueError(f"No JSON detected in model output: {text[:200]!r}")

    start = min(candidates)
    obj, _end = json.JSONDecoder().raw_decode(text[start:])
    return obj


# ----------------------------------------------------- model -------
@lru_cache(maxsize=1)
def load_model() -> tuple[Any, Any]:
    """Download (if needed) and load Gemma 4 with 4-bit NF4 quantization."""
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
            "type and select a GPU (T4 / L4 / A100)."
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


def generate_json(prompt: str, max_new_tokens: int = 1024) -> Any:
    """Text completion + JSON parsing with one self-repair retry on failure."""
    full_prompt = (
        prompt
        + "\n\nReturn ONLY valid JSON. No markdown, no comments, no extra text."
    )

    last_err: Exception | None = None
    for _ in range(2):
        raw = generate(full_prompt, max_new_tokens=max_new_tokens)
        try:
            return _extract_json(raw)
        except (json.JSONDecodeError, ValueError) as err:
            last_err = err
            full_prompt += (
                f"\n\nYour previous reply was not valid JSON ({err}). "
                "Reply with valid JSON only."
            )
    raise ValueError(f"Failed to parse JSON after 2 attempts: {last_err}")

"""LLM abstraction layer — pluggable backends behind a stable interface.

The rest of the pipeline (``stages.py`` / ``agents.py``) only ever imports
``generate`` and ``generate_json`` from here, so swapping the underlying
engine is a one-line config change with **no** code edits downstream and
**no** change to the UI / display layer.

Public surface (unchanged from the old ``src.gemma``)
-----------------------------------------------------
* ``generate(prompt)``      — plain text completion.
* ``generate_json(prompt)`` — completion parsed as JSON (one self-repair
                              retry on a malformed reply).

Backend selection
-----------------
``settings.llm.backend`` picks the engine:

* ``"hf"``     — local open-weight model via HuggingFace transformers
                 (Gemma 4 / Phi-4 / Qwen / Llama / ... ; 4-bit, single GPU).
                 Implemented in :mod:`src.llm.hf_local`.
* ``"ollama"`` — local model served by Ollama and accessed over HTTP.
                 Implemented in :mod:`src.llm.ollama_local`.

Backends are imported **lazily** (only the active one is imported) so that,
e.g., selecting ``"ollama"`` never pulls in ``torch`` or loads the HuggingFace
model into the application process.
"""
from __future__ import annotations

import json
import re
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


# ----------------------------------------------------- dispatch ----
def _backend_generate(prompt: str, max_new_tokens: int) -> str:
    """Route a single text completion to the configured backend."""
    backend = settings.llm.backend.lower()
    if backend in ("hf", "local", "gemma", "huggingface"):
        from src.llm.hf_local import generate as _gen
    elif backend in ("ollama", "ollama-local", "ollama_local"):
        from src.llm.ollama_local import generate as _gen
    else:
        raise ValueError(
            f"Unknown LLM_BACKEND {settings.llm.backend!r}. "
            "Expected 'hf' (HuggingFace) or 'ollama' (local Ollama server)."
        )
    return _gen(prompt, max_new_tokens=max_new_tokens)


# --------------------------------------------------- generation ----
def generate(prompt: str, max_new_tokens: int = 512) -> str:
    """Single-turn text completion via the active backend.

    Deterministic where the backend allows it (greedy decoding for ``hf``;
    temperature zero for ``ollama``).
    """
    return _backend_generate(prompt, max_new_tokens)


def generate_json(prompt: str, max_new_tokens: int = 1024) -> Any:
    """Text completion + JSON parsing with one self-repair retry on failure.

    This loop is backend-agnostic: it calls the module-level :func:`generate`
    (so swapping backends — or patching it in tests — is transparent here).
    """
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

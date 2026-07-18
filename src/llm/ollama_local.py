"""Local Ollama backend accessed through the Ollama REST API.

The Ollama daemon owns model loading and quantization. This adapter only
implements the same ``generate(prompt, max_new_tokens) -> str`` contract as
the HuggingFace backend, so the pipeline and UI remain backend-agnostic.
"""
from __future__ import annotations

from typing import Any

import requests

from config import settings


def generate(prompt: str, max_new_tokens: int = 512) -> str:
    """Return one non-streaming chat completion from the local Ollama server."""
    cfg = settings.llm
    url = f"{cfg.ollama_base_url.rstrip('/')}/api/chat"
    payload: dict[str, Any] = {
        "model": cfg.ollama_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": cfg.ollama_think,
        "keep_alive": cfg.ollama_keep_alive,
        "options": {
            "temperature": 0,
            "num_predict": max_new_tokens,
            "num_ctx": cfg.ollama_num_ctx,
        },
    }

    # ``generate_json`` appends this exact instruction. Ollama's JSON mode
    # constrains the model to syntactically valid JSON while leaving ordinary
    # text generation unchanged. The prompt still describes the required
    # schema and whether the top-level value is an object or an array.
    if "Return ONLY valid JSON." in prompt:
        payload["format"] = "json"

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=cfg.ollama_timeout,
        )
        response.raise_for_status()
    except requests.ConnectionError as err:
        raise RuntimeError(
            f"Cannot connect to Ollama at {cfg.ollama_base_url!r}. "
            "Start Ollama and verify OLLAMA_BASE_URL."
        ) from err
    except requests.Timeout as err:
        raise RuntimeError(
            f"Ollama timed out after {cfg.ollama_timeout}s while running "
            f"{cfg.ollama_model!r}."
        ) from err
    except requests.HTTPError as err:
        detail = (getattr(err.response, "text", "") or "").strip()[:500]
        suffix = f" Response: {detail}" if detail else ""
        raise RuntimeError(
            f"Ollama returned an HTTP error for model {cfg.ollama_model!r}."
            f"{suffix} Ensure the model is installed with "
            f"`ollama pull {cfg.ollama_model}`."
        ) from err
    except requests.RequestException as err:
        raise RuntimeError(f"Ollama request failed: {err}") from err

    try:
        body = response.json()
    except (requests.JSONDecodeError, ValueError) as err:
        raise RuntimeError(
            f"Ollama returned invalid JSON: {response.text[:500]!r}"
        ) from err

    try:
        content = body["message"]["content"]
    except (KeyError, TypeError) as err:
        raise RuntimeError(f"Unexpected Ollama response: {body!r}") from err

    if not isinstance(content, str) or not content.strip():
        raise RuntimeError(f"Ollama returned empty message content: {body!r}")

    return content.strip()

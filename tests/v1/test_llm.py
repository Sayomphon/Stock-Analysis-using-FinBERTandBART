"""Unit tests for ``src/llm`` — JSON extractor and the retry path
of :func:`generate_json` (backend-agnostic dispatcher)."""
from __future__ import annotations

import pytest

from src.llm import _extract_json, generate_json


# ───────────────────────────────────────── _extract_json ───────────
def test_extract_json_fenced_block():
    text = "Sure, here:\n```json\n[1, 2, 3]\n```\nDone."
    assert _extract_json(text) == [1, 2, 3]


def test_extract_json_fenced_without_lang_tag():
    text = "Output:\n```\n{\"a\": 1}\n```"
    assert _extract_json(text) == {"a": 1}


def test_extract_json_raw_array():
    text = "Here it is: [{\"x\": 1}, {\"x\": 2}] trailing junk"
    out = _extract_json(text)
    assert isinstance(out, list)
    assert out[0]["x"] == 1


def test_extract_json_raw_object():
    text = "{\"stance\": \"BUY\", \"confidence\": 0.8}"
    out = _extract_json(text)
    assert out["stance"] == "BUY"


def test_extract_json_picks_earliest_json():
    """When [ appears before {, the array is parsed."""
    text = "intro [1, 2] then {\"a\": 1}"
    assert _extract_json(text) == [1, 2]


def test_extract_json_raises_when_no_json():
    with pytest.raises(ValueError, match="No JSON detected"):
        _extract_json("just some prose without any braces or brackets")


# ───────────────────────────────────────── generate_json retry ─────
def test_generate_json_succeeds_on_first_try(monkeypatch):
    monkeypatch.setattr("src.llm.generate", lambda p, max_new_tokens=1024: '{"ok": true}')
    out = generate_json("anything")
    assert out == {"ok": True}


def test_generate_json_retries_then_succeeds(monkeypatch):
    """First call returns garbage, second call returns valid JSON."""
    calls = {"n": 0}

    def fake_generate(prompt, max_new_tokens=1024):
        calls["n"] += 1
        if calls["n"] == 1:
            return "I'm not going to give you JSON, sorry"
        return '{"stance": "HOLD"}'

    monkeypatch.setattr("src.llm.generate", fake_generate)
    out = generate_json("anything")
    assert calls["n"] == 2
    assert out == {"stance": "HOLD"}


def test_generate_json_gives_up_after_two_attempts(monkeypatch):
    monkeypatch.setattr(
        "src.llm.generate", lambda p, max_new_tokens=1024: "still no json"
    )
    with pytest.raises(ValueError, match="Failed to parse JSON"):
        generate_json("anything")

"""Unit tests for the Ollama adapter and LLM backend dispatcher.

No real Ollama server or model is used; HTTP calls are monkeypatched so the
suite stays deterministic and fully offline.
"""
from __future__ import annotations

import requests
import pytest

import src.llm as llm
from src.llm import hf_local, ollama_local


class _FakeResponse:
    def __init__(self, body=None, *, status_code: int = 200, text: str = ""):
        self._body = body
        self.status_code = status_code
        self.text = text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def json(self):
        if isinstance(self._body, Exception):
            raise self._body
        return self._body


def test_generate_sends_expected_chat_request(monkeypatch):
    captured = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return _FakeResponse({"message": {"content": "  hello world  "}})

    monkeypatch.setattr(ollama_local.requests, "post", fake_post)
    monkeypatch.setattr(llm.settings.llm, "ollama_base_url", "http://ollama:11434/")
    monkeypatch.setattr(llm.settings.llm, "ollama_model", "gemma4:12b")
    monkeypatch.setattr(llm.settings.llm, "ollama_timeout", 321)
    monkeypatch.setattr(llm.settings.llm, "ollama_num_ctx", 8192)
    monkeypatch.setattr(llm.settings.llm, "ollama_keep_alive", "10m")
    monkeypatch.setattr(llm.settings.llm, "ollama_think", False)

    result = ollama_local.generate("ping", max_new_tokens=123)

    assert result == "hello world"
    assert captured["url"] == "http://ollama:11434/api/chat"
    assert captured["timeout"] == 321
    assert captured["json"] == {
        "model": "gemma4:12b",
        "messages": [{"role": "user", "content": "ping"}],
        "stream": False,
        "think": False,
        "keep_alive": "10m",
        "options": {
            "temperature": 0,
            "num_predict": 123,
            "num_ctx": 8192,
        },
    }


def test_generate_enables_json_mode_for_json_prompt(monkeypatch):
    captured = {}

    def fake_post(_url, **kwargs):
        captured.update(kwargs)
        return _FakeResponse({"message": {"content": '{"ok":true}'}})

    monkeypatch.setattr(ollama_local.requests, "post", fake_post)

    result = ollama_local.generate(
        "Return ONLY valid JSON. No markdown, no comments, no extra text."
    )

    assert result == '{"ok":true}'
    assert captured["json"]["format"] == "json"


def test_generate_reports_connection_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(ollama_local.requests, "post", fail)
    with pytest.raises(RuntimeError, match="Cannot connect to Ollama"):
        ollama_local.generate("ping")


def test_generate_reports_timeout(monkeypatch):
    def fail(*args, **kwargs):
        raise requests.Timeout("slow")

    monkeypatch.setattr(ollama_local.requests, "post", fail)
    with pytest.raises(RuntimeError, match="Ollama timed out"):
        ollama_local.generate("ping")


def test_generate_reports_http_error_and_pull_hint(monkeypatch):
    monkeypatch.setattr(
        ollama_local.requests,
        "post",
        lambda *args, **kwargs: _FakeResponse(
            status_code=404,
            text='{"error":"model not found"}',
        ),
    )

    with pytest.raises(RuntimeError, match="ollama pull"):
        ollama_local.generate("ping")


def test_generate_rejects_invalid_json(monkeypatch):
    monkeypatch.setattr(
        ollama_local.requests,
        "post",
        lambda *args, **kwargs: _FakeResponse(
            ValueError("invalid JSON"),
            text="not-json",
        ),
    )

    with pytest.raises(RuntimeError, match="invalid JSON"):
        ollama_local.generate("ping")


@pytest.mark.parametrize(
    "body, message",
    [
        ({"done": True}, "Unexpected Ollama response"),
        ({"message": {"content": ""}}, "empty message content"),
    ],
)
def test_generate_rejects_invalid_message(monkeypatch, body, message):
    monkeypatch.setattr(
        ollama_local.requests,
        "post",
        lambda *args, **kwargs: _FakeResponse(body),
    )

    with pytest.raises(RuntimeError, match=message):
        ollama_local.generate("ping")


def test_dispatcher_routes_to_ollama(monkeypatch):
    monkeypatch.setattr(llm.settings.llm, "backend", "ollama")
    monkeypatch.setattr(
        ollama_local,
        "generate",
        lambda prompt, max_new_tokens=512: "via-ollama",
    )
    assert llm._backend_generate("hi", 512) == "via-ollama"


def test_dispatcher_routes_to_hf(monkeypatch):
    monkeypatch.setattr(llm.settings.llm, "backend", "hf")
    monkeypatch.setattr(
        hf_local,
        "generate",
        lambda prompt, max_new_tokens=512: "via-hf",
    )
    assert llm._backend_generate("hi", 512) == "via-hf"


def test_dispatcher_rejects_unknown_backend(monkeypatch):
    monkeypatch.setattr(llm.settings.llm, "backend", "banana")
    with pytest.raises(ValueError, match="Unknown LLM_BACKEND"):
        llm._backend_generate("hi", 512)

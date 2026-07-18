"""Focused tests for LLM stage output contracts."""
from __future__ import annotations

from src import stages


def _news() -> list[dict]:
    return [
        {
            "title": "First headline",
            "description": "First description",
            "published_at": "2026-07-18T01:00:00Z",
        },
        {
            "title": "Second headline",
            "description": "Second description",
            "published_at": "2026-07-18T02:00:00Z",
        },
    ]


def test_score_news_unwraps_scores_object_and_restores_titles(monkeypatch):
    model_output = {
        "scores": [
            {
                "index": 1,
                "polarity": 0.7,
                "impact": "high",
                "horizon": "mid",
                "key_event": "upgrade",
                "rationale": "Analyst expectations improved.",
            },
            {
                "index": 2,
                "polarity": -0.2,
                "impact": "low",
                "horizon": "short",
                "key_event": "profit_taking",
                "rationale": "Some investors reduced exposure.",
            },
        ]
    }
    monkeypatch.setattr(stages, "generate_json", lambda *_args, **_kwargs: model_output)

    result = stages.score_news("AAPL", _news())

    assert [item["index"] for item in result] == [1, 2]
    assert [item["title"] for item in result] == [
        "First headline",
        "Second headline",
    ]
    assert [item["polarity"] for item in result] == [0.7, -0.2]


def test_score_news_keeps_legacy_top_level_array(monkeypatch):
    model_output = [
        {"index": 1, "polarity": 0.1},
        {"index": 2, "polarity": -0.1},
    ]
    monkeypatch.setattr(stages, "generate_json", lambda *_args, **_kwargs: model_output)

    result = stages.score_news("AAPL", _news())

    assert [item["title"] for item in result] == [
        "First headline",
        "Second headline",
    ]

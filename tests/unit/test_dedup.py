"""Unit tests for core/dedup.py — document dedup classes (DATA-010)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from core.dedup import DedupAssignment, DedupCandidate, classify_documents
from core.models import DedupClass, content_hash

STORY = "Apple quarterly revenue rises 12 percent on strong iPhone sales"
REWORDED = "Strong iPhone sales lift Apple quarterly revenue 12 percent"
SAME_STORY_OTHER_ANGLE = (
    "Apple reports quarterly revenue up 12 percent as services expand"
)
UNRELATED = "Microsoft unveils new datacenter investment in Wisconsin"


def candidate(
    document_id: str,
    text: str,
    *,
    publisher: str = "Reuters",
    url: str | None = None,
    hour: int = 12,
) -> DedupCandidate:
    return DedupCandidate(
        document_id=document_id,
        content_hash=content_hash(text),
        text=text,
        publisher=publisher,
        url=url or f"https://news.example.com/{document_id}",
        published_at=datetime(2026, 8, 24, hour, tzinfo=UTC),
    )


class TestClassifyDocuments:
    def test_identical_content_is_a_duplicate_of_the_earliest(self) -> None:
        earlier = candidate("n1", STORY, hour=8)
        later = candidate("n2", STORY, hour=9)
        result = classify_documents([later, earlier])
        assert result["n1"] == DedupAssignment(DedupClass.ORIGINAL, None)
        assert result["n2"] == DedupAssignment(DedupClass.DUPLICATE, "n1")

    def test_same_url_is_a_duplicate_even_when_the_text_changed(self) -> None:
        url = "https://news.example.com/apple-q3"
        first = candidate("n1", STORY, url=url, hour=8)
        updated = candidate("n2", UNRELATED, url=url, hour=9)
        result = classify_documents([first, updated])
        assert result["n2"] == DedupAssignment(DedupClass.DUPLICATE, "n1")

    def test_rewritten_story_is_syndicated(self) -> None:
        original = candidate("n1", STORY, hour=8)
        rewrite = candidate("n2", REWORDED, publisher="Some Wire", hour=9)
        result = classify_documents([original, rewrite])
        assert result["n2"] == DedupAssignment(DedupClass.SYNDICATED, "n1")

    def test_related_story_from_another_publisher_is_independent(self) -> None:
        original = candidate("n1", STORY, publisher="Reuters", hour=8)
        other = candidate("n2", SAME_STORY_OTHER_ANGLE, publisher="Bloomberg", hour=9)
        result = classify_documents([original, other])
        assert result["n2"] == DedupAssignment(DedupClass.INDEPENDENT, "n1")

    def test_related_story_from_the_same_publisher_is_syndicated(self) -> None:
        original = candidate("n1", STORY, publisher="Reuters", hour=8)
        follow_up = candidate("n2", SAME_STORY_OTHER_ANGLE, publisher="Reuters", hour=9)
        result = classify_documents([original, follow_up])
        assert result["n2"] == DedupAssignment(DedupClass.SYNDICATED, "n1")

    def test_unrelated_stories_stay_original(self) -> None:
        result = classify_documents(
            [candidate("n1", STORY, hour=8), candidate("n2", UNRELATED, hour=9)]
        )
        assert result["n1"].dedup_class is DedupClass.ORIGINAL
        assert result["n2"].dedup_class is DedupClass.ORIGINAL

    def test_missing_published_at_sorts_first_and_ids_break_ties(self) -> None:
        undated = DedupCandidate(
            document_id="n9", content_hash=content_hash(STORY), text=STORY
        )
        dated = candidate("n1", STORY, hour=8)
        result = classify_documents([dated, undated])
        assert result["n9"] == DedupAssignment(DedupClass.ORIGINAL, None)
        assert result["n1"] == DedupAssignment(DedupClass.DUPLICATE, "n9")

    def test_duplicate_document_ids_are_rejected(self) -> None:
        doc = candidate("n1", STORY)
        with pytest.raises(ValueError, match="unique"):
            classify_documents([doc, doc])

    def test_empty_batch_yields_no_assignments(self) -> None:
        assert classify_documents([]) == {}


class TestDedupAssignment:
    def test_original_must_not_carry_a_group_id(self) -> None:
        with pytest.raises(ValueError, match="group id"):
            DedupAssignment(DedupClass.ORIGINAL, "n1")

    def test_non_original_requires_a_group_id(self) -> None:
        with pytest.raises(ValueError, match="group id"):
            DedupAssignment(DedupClass.SYNDICATED, None)

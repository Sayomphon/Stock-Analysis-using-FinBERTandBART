"""core/dedup.py — document-level deduplication of one fetch batch (DATA-010).

Classifies news documents before they enter an evidence pack:

* ``ORIGINAL``    — first document of its story group (or standalone);
* ``DUPLICATE``   — identical content or the same canonical URL;
* ``SYNDICATED``  — the same story rewritten (a wire copy or the same
  publisher's update) — it adds no source diversity;
* ``INDEPENDENT`` — separate reporting of the same story by a different
  publisher — it counts toward corroboration (source_policy §corroboration).

Deterministic and pure: documents are ordered by publication time, each is
compared against the head of every existing group, and the earliest match
wins. Work is bounded by the evidence-pack document cap (≤200), so the
pairwise comparison stays trivial. Similarity thresholds are tunables in
the spirit of D-009: starting assumptions, to be recalibrated against real
snapshots in Week 5.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from rapidfuzz import fuzz, utils

from core.models import DedupClass

# Token-set similarity (0-100) at or above which two texts are the same
# story: rewritten headlines/wire copies score high here even when word
# order and padding differ.
SYNDICATED_MIN_SCORE = 90.0
# Above this, texts from *different* publishers are treated as independent
# coverage of the same story; below it they are unrelated documents.
RELATED_MIN_SCORE = 70.0

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True)
class DedupCandidate:
    """The comparable identity of one fetched document.

    ``text`` is the sanitised comparison text (headline plus summary for
    news); ``content_hash`` is the canonical text's SHA-256.
    """

    document_id: str
    content_hash: str
    text: str
    publisher: str | None = None
    url: str | None = None
    published_at: datetime | None = None


@dataclass(frozen=True)
class DedupAssignment:
    """Classification of one document; ``group_id`` names the group head."""

    dedup_class: DedupClass
    group_id: str | None

    def __post_init__(self) -> None:
        if (self.dedup_class is DedupClass.ORIGINAL) != (self.group_id is None):
            raise ValueError("exactly the non-ORIGINAL classes carry a group id")


def classify_documents(
    candidates: list[DedupCandidate],
) -> dict[str, DedupAssignment]:
    """Assign a dedup class (and group head) to every candidate.

    The earliest document of a story — by ``published_at``, then
    ``document_id`` as the deterministic tiebreak — becomes the group head
    and stays ``ORIGINAL``; later members point at it via ``group_id``.
    Raises ``ValueError`` on duplicate document ids: ids are unique within
    a pack by contract.
    """
    if len({c.document_id for c in candidates}) != len(candidates):
        raise ValueError("candidate document ids must be unique")

    ordered = sorted(
        candidates, key=lambda c: (c.published_at or _EPOCH, c.document_id)
    )
    heads: list[DedupCandidate] = []
    assignments: dict[str, DedupAssignment] = {}
    for candidate in ordered:
        match = _classify_against_heads(candidate, heads)
        if match is None:
            heads.append(candidate)
            assignments[candidate.document_id] = DedupAssignment(
                DedupClass.ORIGINAL, None
            )
        else:
            dedup_class, head = match
            assignments[candidate.document_id] = DedupAssignment(
                dedup_class, head.document_id
            )
    return assignments


def _classify_against_heads(
    candidate: DedupCandidate, heads: list[DedupCandidate]
) -> tuple[DedupClass, DedupCandidate] | None:
    """First matching group head wins; ``None`` starts a new group."""
    for head in heads:
        if candidate.content_hash == head.content_hash or (
            candidate.url is not None and candidate.url == head.url
        ):
            return DedupClass.DUPLICATE, head
        score = fuzz.token_set_ratio(
            candidate.text, head.text, processor=utils.default_process
        )
        if score >= SYNDICATED_MIN_SCORE:
            return DedupClass.SYNDICATED, head
        if score >= RELATED_MIN_SCORE:
            same_publisher = (
                candidate.publisher is not None
                and candidate.publisher == head.publisher
            )
            # The same publisher re-covering its own story adds no source
            # diversity, so only a different publisher is independent.
            cls = DedupClass.SYNDICATED if same_publisher else DedupClass.INDEPENDENT
            return cls, head
    return None

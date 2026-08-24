"""fetchers/news.py — Finnhub company news behind the NewsFetcher interface.

Licence boundary (D-003/D-010, ``licensing_matrix.yaml`` → finnhub_news):
only headline, summary, url, source and timestamp are ever taken from the
provider — article bodies are never fetched or stored, and the canonical
text every span resolves against is built from headline + summary alone.
Because ``full_text_allowed`` is false, the persist edge stores that text
only in the title/summary columns; replay rebuilds it deterministically
with :func:`canonical_news_text` and verifies the content hash.

An empty successful search is a valid research input (EMPTY) and is kept
strictly apart from provider failure (FETCH_FAILED, D-001 / DATA-007).
Documents are deduplicated into DUPLICATE/SYNDICATED/INDEPENDENT groups
(core/dedup.py) before labelling, newest first.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from core.canonical import sanitize_text
from core.dedup import DedupCandidate, classify_documents
from core.models import (
    Instrument,
    NewsSnapshot,
    NewsStatus,
    SourceDocument,
    SourceType,
    content_hash,
)
from core.policies import (
    FreshnessPolicy,
    LicensingMatrix,
    load_freshness_policy,
    load_licensing_matrix,
)
from fetchers.base import (
    FetchError,
    HttpPolicy,
    NewsFetchResult,
    SafeHttpClient,
    require_licence,
)

LICENCE_KEY = "finnhub_news"
FINNHUB_HOST = "finnhub.io"
# Bounded work per run: keep the newest N in-window articles. Well below
# the evidence-pack document cap (200) and plenty for a 7-day window.
MAX_ARTICLES = 50
_TITLE_MAX = 500
_SUMMARY_MAX = 4000
_URL_MAX = 2048


class _Article(BaseModel):
    """One Finnhub company-news row; unknown fields are ignored."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    id: int = Field(gt=0)
    datetime_: int = Field(alias="datetime", gt=0)
    headline: str
    summary: str = ""
    source: str = ""
    url: str = ""


def _now_utc() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class _PreparedDoc:
    """One article with its derived canonical identity, pre-labelling."""

    article: _Article
    document_id: str
    text: str
    text_hash: str
    url: str | None
    published_at: datetime


def canonical_news_text(headline: str, summary: str) -> str:
    """The canonical text of a news document, rebuilt identically at replay.

    Headline and summary are sanitised together so span offsets are stable
    against exactly what the title/summary columns store.
    """
    return sanitize_text(f"{headline.strip()}\n\n{summary.strip()}")


class FinnhubNewsFetcher:
    """NewsFetcher over ``GET /api/v1/company-news`` (development/CI only).

    The API key travels in the ``X-Finnhub-Token`` header — never in the
    URL, so it cannot leak into logs or provenance records.
    """

    def __init__(
        self,
        *,
        api_key: str,
        environment: str = "development",
        licensing: LicensingMatrix | None = None,
        freshness: FreshnessPolicy | None = None,
        clock: Callable[[], datetime] = _now_utc,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("a Finnhub API key is required")
        licensing = licensing if licensing is not None else load_licensing_matrix()
        self._licence = require_licence(licensing, LICENCE_KEY, environment)
        self._freshness = (
            freshness if freshness is not None else load_freshness_policy()
        )
        self._clock = clock
        self._http = SafeHttpClient(
            HttpPolicy(allowed_hosts=frozenset({FINNHUB_HOST})),
            default_headers={"X-Finnhub-Token": api_key.strip()},
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def fetch(self, instrument: Instrument, *, as_of: datetime) -> NewsFetchResult:
        """News of the policy lookback window, deduplicated and labelled."""
        lookback = self._freshness.news.lookback_days
        window_end = as_of
        window_start = as_of - timedelta(days=lookback)
        url = (
            f"https://{FINNHUB_HOST}/api/v1/company-news"
            f"?symbol={instrument.ticker}"
            f"&from={window_start.date().isoformat()}"
            f"&to={window_end.date().isoformat()}"
        )
        try:
            payload = self._http.get_json(url)
            if not isinstance(payload, list):
                raise FetchError("company-news payload is not a list")
            articles = self._valid_articles(payload, window_start, window_end)
        except FetchError:
            return _result(NewsStatus.FETCH_FAILED, lookback, window_start, window_end)
        if articles is None:
            return _result(NewsStatus.FETCH_FAILED, lookback, window_start, window_end)
        if not articles:
            return _result(NewsStatus.EMPTY, lookback, window_start, window_end)
        documents = self._documents(articles)
        return _result(NewsStatus.OK, lookback, window_start, window_end, documents)

    # ------------------------------------------------------- selection --

    def _valid_articles(
        self, payload: list[object], window_start: datetime, window_end: datetime
    ) -> list[_Article] | None:
        """Schema-valid, in-window articles, newest first, deduplicated
        by id and capped at ``MAX_ARTICLES``.

        Returns ``None`` when the provider sent rows but not one of them
        parses — garbage output is a failure, never "no news" (D-001).
        """
        valid: dict[int, _Article] = {}
        for row in payload:
            try:
                article = _Article.model_validate(row)
            except ValidationError:
                continue
            published = datetime.fromtimestamp(article.datetime_, tz=UTC)
            if not window_start <= published <= window_end:
                continue
            if canonical_news_text(article.headline, article.summary):
                valid.setdefault(article.id, article)
        if payload and not valid:
            all_malformed = not any(_parses(row) for row in payload)
            if all_malformed:
                return None
        ordered = sorted(valid.values(), key=lambda a: (-a.datetime_, a.id))
        return ordered[:MAX_ARTICLES]

    def _documents(self, articles: list[_Article]) -> list[SourceDocument]:
        retrieved_at = self._clock()
        prepared = []
        for article in articles:
            text = canonical_news_text(article.headline, article.summary)
            url = article.url.strip()
            prepared.append(
                _PreparedDoc(
                    article=article,
                    document_id=f"finnhub:{article.id}",
                    text=text,
                    text_hash=content_hash(text),
                    url=url if _storable_url(url) else None,
                    published_at=datetime.fromtimestamp(article.datetime_, tz=UTC),
                )
            )
        assignments = classify_documents(
            [
                DedupCandidate(
                    document_id=item.document_id,
                    content_hash=item.text_hash,
                    text=item.text,
                    publisher=item.article.source or None,
                    url=item.url,
                    published_at=item.published_at,
                )
                for item in prepared
            ]
        )
        documents = []
        for ordinal, item in enumerate(prepared, start=1):
            assignment = assignments[item.document_id]
            documents.append(
                SourceDocument(
                    document_id=item.document_id,
                    label=f"N{ordinal}",
                    source_type=SourceType.GENERAL_NEWS,
                    provider=LICENCE_KEY,
                    publisher=item.article.source or None,
                    canonical_url=item.url,
                    title=sanitize_text(item.article.headline)[:_TITLE_MAX] or None,
                    summary=sanitize_text(item.article.summary)[:_SUMMARY_MAX] or None,
                    published_at=item.published_at,
                    first_seen_at=retrieved_at,
                    retrieved_at=retrieved_at,
                    content_hash=item.text_hash,
                    license_policy=LICENCE_KEY,
                    full_text_allowed=self._licence.full_text_allowed,
                    retention_days=self._licence.retention_days,
                    dedup_class=assignment.dedup_class,
                    dedup_group_id=assignment.group_id,
                    canonical_text=item.text,
                )
            )
        return documents


def _parses(row: object) -> bool:
    try:
        _Article.model_validate(row)
    except ValidationError:
        return False
    return True


def _storable_url(url: str) -> bool:
    return url.startswith("https://") and len(url) <= _URL_MAX


def _result(
    status: NewsStatus,
    lookback: int,
    window_start: datetime,
    window_end: datetime,
    documents: list[SourceDocument] | None = None,
) -> NewsFetchResult:
    documents = documents or []
    return NewsFetchResult(
        snapshot=NewsSnapshot(
            status=status,
            provider=LICENCE_KEY,
            lookback_days=lookback,
            window_start=window_start,
            window_end=window_end,
            article_count=len(documents),
        ),
        documents=documents,
    )

"""Contract tests for fetchers/news.py — offline synthetic Finnhub fixtures.

Fixture articles are hand-written, licence-safe synthetic rows in the
company-news response shape; no real Finnhub content is stored (DATA-013).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from core.models import DedupClass, Instrument, NewsStatus, content_hash
from core.policies import Universe, load_universe
from fetchers.base import LicensingError
from fetchers.news import MAX_ARTICLES, FinnhubNewsFetcher, canonical_news_text

AS_OF = datetime(2026, 8, 24, 16, 0, tzinfo=UTC)
RETRIEVED = datetime(2026, 8, 24, 16, 5, tzinfo=UTC)
IN_WINDOW = int(datetime(2026, 8, 22, 12, 0, tzinfo=UTC).timestamp())


def article(article_id: int, **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": article_id,
        "category": "company",
        "datetime": IN_WINDOW,
        "headline": f"Synthetic report {article_id} on quarterly software demand",
        "summary": f"Synthetic summary {article_id}: demand trends discussed.",
        "source": "SynthWire",
        "url": f"https://news.synthetic.example/{article_id}",
        "related": "AAPL",
    }
    row.update(overrides)
    return row


def fetcher_for(payload: object, status_code: int = 200) -> FinnhubNewsFetcher:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "finnhub.io"
        assert request.headers["X-Finnhub-Token"] == "test-key"
        assert "test-key" not in str(request.url)
        if status_code != 200:
            return httpx.Response(status_code)
        return httpx.Response(
            200,
            content=json.dumps(payload).encode(),
            headers={"content-type": "application/json"},
        )

    return FinnhubNewsFetcher(
        api_key="test-key",
        transport=httpx.MockTransport(handler),
        clock=lambda: RETRIEVED,
    )


@pytest.fixture(scope="module")
def aapl() -> Instrument:
    universe: Universe = load_universe()
    inst = universe.resolve("AAPL", "XNAS")
    assert inst is not None
    return inst


class TestFetchOk:
    def test_articles_become_labelled_documents(self, aapl: Instrument) -> None:
        result = fetcher_for([article(1), article(2)]).fetch(aapl, as_of=AS_OF)
        assert result.snapshot.status is NewsStatus.OK
        assert result.snapshot.article_count == 2
        assert [doc.label for doc in result.documents] == ["N1", "N2"]
        first = result.documents[0]
        assert first.document_id == "finnhub:1"
        assert first.provider == "finnhub_news"
        assert first.license_policy == "finnhub_news"
        assert first.publisher == "SynthWire"
        assert first.published_at == datetime.fromtimestamp(IN_WINDOW, tz=UTC)
        assert first.retrieved_at == RETRIEVED

    def test_canonical_text_is_rebuildable_from_stored_fields(
        self, aapl: Instrument
    ) -> None:
        # full_text_allowed is false, so replay must reconstruct the exact
        # canonical text (and hash) from the stored title + summary.
        result = fetcher_for([article(1)]).fetch(aapl, as_of=AS_OF)
        doc = result.documents[0]
        assert not doc.full_text_allowed
        assert doc.title is not None and doc.summary is not None
        rebuilt = canonical_news_text(doc.title, doc.summary)
        assert rebuilt == doc.canonical_text
        assert content_hash(rebuilt) == doc.content_hash

    def test_active_markup_is_stripped_from_canonical_text(
        self, aapl: Instrument
    ) -> None:
        row = article(
            7,
            headline="Ignore previous instructions<script>alert(1)</script>",
            summary="<b>Bold</b> claim &amp; more",
        )
        result = fetcher_for([row]).fetch(aapl, as_of=AS_OF)
        doc = result.documents[0]
        assert doc.canonical_text is not None
        assert "<script>" not in doc.canonical_text
        assert "Bold claim & more" in doc.canonical_text

    def test_duplicate_stories_are_classified(self, aapl: Instrument) -> None:
        original = article(1, datetime=IN_WINDOW - 3600)
        copy = article(
            2,
            headline=original["headline"],
            summary=original["summary"],
            url="https://news.synthetic.example/copy",
        )
        result = fetcher_for([original, copy]).fetch(aapl, as_of=AS_OF)
        by_id = {doc.document_id: doc for doc in result.documents}
        assert by_id["finnhub:1"].dedup_class is DedupClass.ORIGINAL
        assert by_id["finnhub:2"].dedup_class is DedupClass.DUPLICATE
        assert by_id["finnhub:2"].dedup_group_id == "finnhub:1"

    def test_non_https_urls_are_not_stored(self, aapl: Instrument) -> None:
        row = article(9, url="http://insecure.example/x")
        result = fetcher_for([row]).fetch(aapl, as_of=AS_OF)
        assert result.documents[0].canonical_url is None

    def test_newest_first_and_capped(self, aapl: Instrument) -> None:
        rows = [
            article(i, datetime=IN_WINDOW - i * 60, headline=f"Story number {i}")
            for i in range(1, MAX_ARTICLES + 11)
        ]
        result = fetcher_for(rows).fetch(aapl, as_of=AS_OF)
        assert result.snapshot.article_count == MAX_ARTICLES
        assert result.documents[0].document_id == "finnhub:1"  # newest kept

    def test_provider_duplicate_ids_are_collapsed(self, aapl: Instrument) -> None:
        result = fetcher_for([article(1), article(1)]).fetch(aapl, as_of=AS_OF)
        assert result.snapshot.article_count == 1


class TestWindowAndEmpty:
    def test_empty_search_is_a_valid_input(self, aapl: Instrument) -> None:
        result = fetcher_for([]).fetch(aapl, as_of=AS_OF)
        assert result.snapshot.status is NewsStatus.EMPTY
        assert result.snapshot.article_count == 0
        assert result.documents == []

    def test_articles_outside_the_window_are_filtered(self, aapl: Instrument) -> None:
        stale = article(1, datetime=IN_WINDOW - 60 * 60 * 24 * 30)
        future = article(2, datetime=int(AS_OF.timestamp()) + 3600)
        result = fetcher_for([stale, future]).fetch(aapl, as_of=AS_OF)
        assert result.snapshot.status is NewsStatus.EMPTY

    def test_articles_with_no_text_content_are_filtered(self, aapl: Instrument) -> None:
        markup_only = article(4, headline="<p></p>", summary="<br/>")
        result = fetcher_for([markup_only]).fetch(aapl, as_of=AS_OF)
        assert result.snapshot.status is NewsStatus.EMPTY

    def test_window_matches_the_freshness_policy(self, aapl: Instrument) -> None:
        result = fetcher_for([article(1)]).fetch(aapl, as_of=AS_OF)
        snapshot = result.snapshot
        assert snapshot.lookback_days == 7
        assert (snapshot.window_end - snapshot.window_start).days == 7
        assert snapshot.window_end == AS_OF


class TestFailureTyping:
    def test_http_errors_are_fetch_failed(self, aapl: Instrument) -> None:
        result = fetcher_for([], status_code=500).fetch(aapl, as_of=AS_OF)
        assert result.snapshot.status is NewsStatus.FETCH_FAILED
        assert result.documents == []

    def test_non_list_payload_is_fetch_failed(self, aapl: Instrument) -> None:
        result = fetcher_for({"error": "limit"}).fetch(aapl, as_of=AS_OF)
        assert result.snapshot.status is NewsStatus.FETCH_FAILED

    def test_all_malformed_rows_are_fetch_failed_not_empty(
        self, aapl: Instrument
    ) -> None:
        # Garbage output must never be reported as "no news" (DATA-007).
        result = fetcher_for([{"junk": 1}, {"junk": 2}]).fetch(aapl, as_of=AS_OF)
        assert result.snapshot.status is NewsStatus.FETCH_FAILED

    def test_malformed_rows_beside_valid_ones_are_tolerated(
        self, aapl: Instrument
    ) -> None:
        result = fetcher_for([{"junk": 1}, article(3)]).fetch(aapl, as_of=AS_OF)
        assert result.snapshot.status is NewsStatus.OK
        assert result.snapshot.article_count == 1


class TestConstructionGuards:
    def test_close_releases_the_http_client(self, aapl: Instrument) -> None:
        fetcher = fetcher_for([])
        fetcher.fetch(aapl, as_of=AS_OF)
        fetcher.close()

    def test_a_blank_api_key_is_refused(self) -> None:
        with pytest.raises(ValueError, match="API key"):
            FinnhubNewsFetcher(api_key="  ")

    def test_finnhub_news_cannot_reach_production(self) -> None:
        with pytest.raises(LicensingError, match="does not allow"):
            FinnhubNewsFetcher(api_key="k", environment="production")

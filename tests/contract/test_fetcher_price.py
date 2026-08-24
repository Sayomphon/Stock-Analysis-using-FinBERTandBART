"""Contract tests for fetchers/price.py — offline, injected bars only."""

from __future__ import annotations

import sys
import types
from collections.abc import Iterator, Sequence
from datetime import UTC, date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from core.models import Instrument, PriceStatus
from core.policies import Universe, load_universe
from fetchers.base import LicensingError
from fetchers.price import PriceBar, YFinancePriceFetcher, yfinance_downloader

ET = ZoneInfo("America/New_York")
# Monday 2026-08-24 10:00 ET — the latest completed session is Friday 21st.
AS_OF = datetime(2026, 8, 24, 10, 0, tzinfo=ET)
RETRIEVED = datetime(2026, 8, 24, 14, 0, tzinfo=UTC)

FRIDAY_BAR = PriceBar(date(2026, 8, 21), raw_close=231.5, adj_close=230.9)
THURSDAY_BAR = PriceBar(date(2026, 8, 20), raw_close=229.0, adj_close=228.4)
MONDAY_PARTIAL = PriceBar(date(2026, 8, 24), raw_close=233.0, adj_close=233.0)


@pytest.fixture(scope="module")
def aapl() -> Instrument:
    universe: Universe = load_universe()
    inst = universe.resolve("AAPL", "XNAS")
    assert inst is not None
    return inst


def fetcher_with(bars: Sequence[PriceBar] | Exception) -> YFinancePriceFetcher:
    def downloader(symbol: str, *, lookback_days: int) -> Sequence[PriceBar]:
        if isinstance(bars, Exception):
            raise bars
        return bars

    return YFinancePriceFetcher(downloader=downloader, clock=lambda: RETRIEVED)


class TestFetch:
    def test_latest_completed_session_is_ok_with_both_closes(
        self, aapl: Instrument
    ) -> None:
        snapshot = fetcher_with([THURSDAY_BAR, FRIDAY_BAR]).fetch(aapl, as_of=AS_OF)
        assert snapshot.status is PriceStatus.OK
        assert snapshot.session_date == date(2026, 8, 21)
        assert snapshot.raw_close == 231.5
        assert snapshot.adj_close == 230.9
        assert snapshot.provider == "yfinance"
        assert snapshot.retrieved_at == RETRIEVED

    def test_partial_session_bars_are_dropped(self, aapl: Instrument) -> None:
        # The provider leaks an intraday bar for today; analysis must use
        # Friday's completed session instead.
        snapshot = fetcher_with([FRIDAY_BAR, MONDAY_PARTIAL]).fetch(aapl, as_of=AS_OF)
        assert snapshot.status is PriceStatus.OK
        assert snapshot.session_date == date(2026, 8, 21)

    def test_old_data_is_stale_not_missing(self, aapl: Instrument) -> None:
        snapshot = fetcher_with([THURSDAY_BAR]).fetch(aapl, as_of=AS_OF)
        assert snapshot.status is PriceStatus.STALE
        assert snapshot.session_date == date(2026, 8, 20)

    def test_no_bars_is_unavailable(self, aapl: Instrument) -> None:
        snapshot = fetcher_with([]).fetch(aapl, as_of=AS_OF)
        assert snapshot.status is PriceStatus.UNAVAILABLE
        assert snapshot.session_date is None

    def test_only_partial_bars_is_unavailable(self, aapl: Instrument) -> None:
        snapshot = fetcher_with([MONDAY_PARTIAL]).fetch(aapl, as_of=AS_OF)
        assert snapshot.status is PriceStatus.UNAVAILABLE

    def test_provider_exceptions_are_fetch_failed(self, aapl: Instrument) -> None:
        snapshot = fetcher_with(RuntimeError("rate limited")).fetch(aapl, as_of=AS_OF)
        assert snapshot.status is PriceStatus.FETCH_FAILED
        assert snapshot.raw_close is None

    @pytest.mark.parametrize(
        "bad_bar",
        [
            PriceBar(date(2026, 8, 21), raw_close=-1.0, adj_close=230.0),
            PriceBar(date(2026, 8, 21), raw_close=231.0, adj_close=0.0),
            PriceBar(date(2026, 8, 21), raw_close=float("nan"), adj_close=230.0),
        ],
    )
    def test_malformed_bars_are_fetch_failed(
        self, aapl: Instrument, bad_bar: PriceBar
    ) -> None:
        # Corrupt provider output is a system failure — it must never be
        # presented as missing evidence (D-001).
        snapshot = fetcher_with([FRIDAY_BAR, bad_bar]).fetch(aapl, as_of=AS_OF)
        assert snapshot.status is PriceStatus.FETCH_FAILED


class TestLicenceGate:
    @pytest.mark.parametrize("environment", ["ci", "production"])
    def test_yfinance_is_development_only(self, environment: str) -> None:
        # DATA-012: no production (or even CI) path may use yfinance.
        with pytest.raises(LicensingError, match="does not allow"):
            YFinancePriceFetcher(
                environment=environment, downloader=lambda s, *, lookback_days: []
            )


# ----------------------------------------------------- downloader port ----
# The real downloader normalises yfinance frames (the V1 port). A minimal
# frame fake exercises that logic without installing the pandas stack.


class FakeLevel(list):
    def unique(self) -> list[str]:
        return list(dict.fromkeys(self))


class FakeMultiIndex:
    """Mimics a two-level pandas MultiIndex column set."""

    levels = ("price", "ticker")

    def __init__(self, pairs: list[tuple[str, str]]) -> None:
        self._pairs = pairs

    def get_level_values(self, level: int) -> FakeLevel:
        return FakeLevel(pair[level] for pair in self._pairs)


class FakeFrame:
    """Just enough of a DataFrame: columns, empty, iterrows."""

    def __init__(self, columns: object, rows: list[tuple[Any, list[Any]]]) -> None:
        self.columns = columns
        self._rows = rows

    @property
    def empty(self) -> bool:
        return not self._rows

    def iterrows(self) -> Iterator[tuple[Any, dict[str, Any]]]:
        for index, values in self._rows:
            yield index, dict(zip(list(self.columns), values, strict=True))


def install_fake_yfinance(monkeypatch: pytest.MonkeyPatch, frame: FakeFrame) -> None:
    module = types.SimpleNamespace(download=lambda **kwargs: frame)
    monkeypatch.setitem(sys.modules, "yfinance", module)


ROW_INDEX = datetime(2026, 8, 21, tzinfo=UTC)


class TestYFinanceDownloader:
    def test_single_index_frame_becomes_bars(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        frame = FakeFrame(
            ["Open", "Close", "Adj Close"],
            [(ROW_INDEX, [230.0, 231.5, 230.9])],
        )
        install_fake_yfinance(monkeypatch, frame)
        bars = yfinance_downloader()("AAPL", lookback_days=14)
        assert list(bars) == [PriceBar(date(2026, 8, 21), 231.5, 230.9)]

    def test_single_ticker_multiindex_is_flattened(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        columns = FakeMultiIndex([("Close", "AAPL"), ("Adj Close", "AAPL")])
        frame = FakeFrame(columns, [(ROW_INDEX, [231.5, 230.9])])
        install_fake_yfinance(monkeypatch, frame)
        bars = yfinance_downloader()("AAPL", lookback_days=14)
        assert list(bars) == [PriceBar(date(2026, 8, 21), 231.5, 230.9)]

    def test_multiple_tickers_for_one_symbol_raise(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        columns = FakeMultiIndex([("Close", "AAPL"), ("Close", "MSFT")])
        install_fake_yfinance(monkeypatch, FakeFrame(columns, [(ROW_INDEX, [1, 2])]))
        with pytest.raises(ValueError, match="multiple tickers"):
            yfinance_downloader()("AAPL", lookback_days=14)

    def test_missing_adjusted_close_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        frame = FakeFrame(["Close"], [(ROW_INDEX, [231.5])])
        install_fake_yfinance(monkeypatch, frame)
        with pytest.raises(ValueError, match="close columns"):
            yfinance_downloader()("AAPL", lookback_days=14)

    def test_rows_without_both_closes_are_dropped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        frame = FakeFrame(
            ["Close", "Adj Close"],
            [
                (ROW_INDEX, [231.5, float("nan")]),
                (datetime(2026, 8, 20, tzinfo=UTC), [229.0, 228.4]),
            ],
        )
        install_fake_yfinance(monkeypatch, frame)
        bars = yfinance_downloader()("AAPL", lookback_days=14)
        assert list(bars) == [PriceBar(date(2026, 8, 20), 229.0, 228.4)]

    def test_an_empty_frame_yields_no_bars(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        install_fake_yfinance(monkeypatch, FakeFrame(["Close", "Adj Close"], []))
        assert list(yfinance_downloader()("AAPL", lookback_days=14)) == []

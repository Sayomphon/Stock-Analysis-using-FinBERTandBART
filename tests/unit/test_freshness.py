"""Unit tests for core/freshness.py — the DOM-009 H2/H3 resolvers.

Expected periods are cross-checked against the real EDGAR filing evidence
recorded in DECISIONS.md D-004 (latest 10-Q/10-K per MVP instrument).
"""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from core.freshness import (
    FormKind,
    XNYSCalendar,
    expected_financial_period,
    latest_completed_session,
    period_end_matches,
    price_status,
)
from core.models import Instrument, PriceStatus
from core.policies import (
    FreshnessPolicy,
    Universe,
    load_freshness_policy,
    load_universe,
)

ET = ZoneInfo("America/New_York")
AS_OF = date(2026, 8, 24)  # a Monday


@pytest.fixture(scope="module")
def policy() -> FreshnessPolicy:
    return load_freshness_policy()


@pytest.fixture(scope="module")
def universe() -> Universe:
    return load_universe()


def instrument(universe: Universe, ticker: str) -> Instrument:
    for inst in universe.instruments:
        if inst.ticker == ticker:
            return inst
    raise AssertionError(f"{ticker} not in universe")


# ============================================================ calendar ====


class TestXNYSCalendar:
    calendar = XNYSCalendar()

    @pytest.mark.parametrize(
        "day",
        [
            date(2026, 8, 24),  # regular Monday
            date(2026, 7, 2),  # Thursday before the observed 4th of July
            date(2021, 12, 31),  # Saturday New Year 2022 is NOT observed
        ],
    )
    def test_regular_sessions(self, day: date) -> None:
        assert self.calendar.is_session(day)

    @pytest.mark.parametrize(
        "day",
        [
            date(2026, 8, 22),  # Saturday
            date(2026, 8, 23),  # Sunday
            date(2026, 1, 1),  # New Year's Day
            date(2026, 1, 19),  # MLK Day (3rd Monday)
            date(2026, 2, 16),  # Washington's Birthday
            date(2026, 4, 3),  # Good Friday (Easter 2026-04-05)
            date(2026, 5, 25),  # Memorial Day
            date(2026, 6, 19),  # Juneteenth
            date(2026, 7, 3),  # Independence Day observed (Jul 4 = Saturday)
            date(2026, 9, 7),  # Labor Day
            date(2026, 11, 26),  # Thanksgiving
            date(2026, 12, 25),  # Christmas
            date(2027, 7, 5),  # Independence Day observed (Jul 4 = Sunday)
        ],
    )
    def test_closed_days(self, day: date) -> None:
        assert not self.calendar.is_session(day)


class TestLatestCompletedSession:
    def test_before_the_close_the_previous_session_counts(
        self, policy: FreshnessPolicy
    ) -> None:
        as_of = datetime(2026, 8, 24, 10, 0, tzinfo=ET)
        assert latest_completed_session(as_of, policy) == date(2026, 8, 21)

    def test_from_the_close_onward_today_counts(self, policy: FreshnessPolicy) -> None:
        as_of = datetime(2026, 8, 24, 16, 0, tzinfo=ET)
        assert latest_completed_session(as_of, policy) == date(2026, 8, 24)

    def test_as_of_is_converted_to_the_policy_timezone(
        self, policy: FreshnessPolicy
    ) -> None:
        # 20:00 UTC == 16:00 EDT — the Monday session has just closed.
        as_of = datetime(2026, 8, 24, 20, 0, tzinfo=ZoneInfo("UTC"))
        assert latest_completed_session(as_of, policy) == date(2026, 8, 24)

    def test_holidays_are_skipped(self, policy: FreshnessPolicy) -> None:
        # Monday 2026-07-06 09:00 walks back over the observed 4th of July
        # (Friday 3rd) and the weekend to Thursday 2026-07-02.
        as_of = datetime(2026, 7, 6, 9, 0, tzinfo=ET)
        assert latest_completed_session(as_of, policy) == date(2026, 7, 2)


class TestPriceStatus:
    def test_latest_completed_session_is_ok(self, policy: FreshnessPolicy) -> None:
        as_of = datetime(2026, 8, 24, 10, 0, tzinfo=ET)
        assert price_status(date(2026, 8, 21), as_of, policy) is PriceStatus.OK

    def test_older_session_is_stale(self, policy: FreshnessPolicy) -> None:
        as_of = datetime(2026, 8, 24, 10, 0, tzinfo=ET)
        assert price_status(date(2026, 8, 20), as_of, policy) is PriceStatus.STALE

    def test_partial_session_is_stale(self, policy: FreshnessPolicy) -> None:
        # A leaked intraday bar for today, before the close, is not data
        # from a completed session.
        as_of = datetime(2026, 8, 24, 10, 0, tzinfo=ET)
        assert price_status(date(2026, 8, 24), as_of, policy) is PriceStatus.STALE

    def test_missing_date_is_unavailable(self, policy: FreshnessPolicy) -> None:
        as_of = datetime(2026, 8, 24, 10, 0, tzinfo=ET)
        assert price_status(None, as_of, policy) is PriceStatus.UNAVAILABLE


# ========================================================= fiscal (H3) ====


class TestExpectedFinancialPeriod:
    @pytest.mark.parametrize(
        ("ticker", "label", "period_end"),
        [
            # Cross-checked against DECISIONS.md D-004: every expected
            # period below is exactly the latest filed 10-Q/10-K period,
            # except MSFT/PG whose FY2026 10-K deadline (Sep 3) has not
            # passed at the 2026-08-24 as_of — H3 demands only Q3.
            ("AAPL", "FY2026-Q3", date(2026, 6, 30)),
            ("MSFT", "FY2026-Q3", date(2026, 3, 31)),
            ("NVDA", "FY2027-Q1", date(2026, 4, 30)),
            ("AMZN", "FY2026-Q2", date(2026, 6, 30)),
            ("GOOGL", "FY2026-Q2", date(2026, 6, 30)),
            ("META", "FY2026-Q2", date(2026, 6, 30)),
            ("WMT", "FY2027-Q1", date(2026, 4, 30)),
            ("JPM", "FY2026-Q2", date(2026, 6, 30)),
            ("JNJ", "FY2026-Q2", date(2026, 6, 30)),
            ("PG", "FY2026-Q3", date(2026, 3, 31)),
        ],
    )
    def test_expected_period_for_every_mvp_instrument(
        self,
        universe: Universe,
        policy: FreshnessPolicy,
        ticker: str,
        label: str,
        period_end: date,
    ) -> None:
        spec = expected_financial_period(instrument(universe, ticker), AS_OF, policy)
        assert spec.label == label
        assert spec.period_end == period_end
        assert spec.form_kind is FormKind.QUARTERLY

    def test_a_period_is_demanded_from_available_from_inclusive(
        self, universe: Universe, policy: FreshnessPolicy
    ) -> None:
        # JNJ FY2026-Q2: Jun 30 + 7d tolerance + 40d deadline + 5d grace.
        jnj = instrument(universe, "JNJ")
        available_from = date(2026, 8, 21)
        before = expected_financial_period(jnj, available_from, policy)
        assert before.label == "FY2026-Q2"
        assert before.available_from == available_from
        day_early = available_from.replace(day=20)
        assert expected_financial_period(jnj, day_early, policy).label == "FY2026-Q1"

    def test_annual_period_uses_the_annual_deadline(
        self, universe: Universe, policy: FreshnessPolicy
    ) -> None:
        # MSFT FY2026 (Jun 30) becomes expected on Jun 30 + 60d + 5d.
        msft = instrument(universe, "MSFT")
        spec = expected_financial_period(msft, date(2026, 9, 3), policy)
        assert spec.label == "FY2026"
        assert spec.form_kind is FormKind.ANNUAL
        assert spec.period_end == date(2026, 6, 30)

    def test_fiscal_year_is_labelled_by_its_end_year(
        self, universe: Universe, policy: FreshnessPolicy
    ) -> None:
        # NVIDIA's fiscal year ending January 2027 is FY2027, so the
        # quarter ending April 2026 is FY2027-Q1 — never FY2026-Q1.
        nvda = instrument(universe, "NVDA")
        spec = expected_financial_period(nvda, AS_OF, policy)
        assert spec.label == "FY2027-Q1"


class TestPeriodEndMatches:
    def test_calendar_quarter_requires_the_exact_month_end(
        self, universe: Universe, policy: FreshnessPolicy
    ) -> None:
        jpm = instrument(universe, "JPM")
        spec = expected_financial_period(jpm, AS_OF, policy)
        assert period_end_matches(spec, date(2026, 6, 30), jpm, policy)
        assert not period_end_matches(spec, date(2026, 6, 29), jpm, policy)

    def test_52_53_week_filers_match_within_the_tolerance(
        self, universe: Universe, policy: FreshnessPolicy
    ) -> None:
        jnj = instrument(universe, "JNJ")
        spec = expected_financial_period(jnj, AS_OF, policy)
        # JNJ's real Q2 statement date (DECISIONS.md D-004).
        assert period_end_matches(spec, date(2026, 6, 28), jnj, policy)
        assert not period_end_matches(spec, date(2026, 6, 20), jnj, policy)

"""core/freshness.py — deterministic freshness resolvers (rubric §3 H2/H3).

Implements the two computations behind ``domain/freshness_policy.yaml``:
which completed market session a price must come from (H2) and which
financial period should already be on EDGAR (H3, the DOM-009 resolver).

Pure functions over validated inputs: no network, no database and no clock
reads — callers pass ``as_of`` explicitly so replay and tests are exact.
The trading calendar is injectable; :class:`XNYSCalendar` covers the regular
NYSE schedule for both MVP venues (XNAS follows the same holidays).
"""

from __future__ import annotations

import calendar as _calendar
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from enum import StrEnum
from typing import Protocol
from zoneinfo import ZoneInfo

from core.models import FiscalCalendar, Instrument, PriceStatus
from core.policies import FreshnessPolicy

_MAX_SESSION_WALK_DAYS = 14  # longest run of non-sessions is far below this


# ============================================================ calendar ====


class TradingCalendar(Protocol):
    """Answers one question: is this date a regular trading session?"""

    def is_session(self, day: date) -> bool: ...


class XNYSCalendar:
    """Regular NYSE session calendar: weekdays minus market holidays.

    Holiday rules follow the published NYSE schedule: New Year's Day,
    Martin Luther King Jr. Day, Washington's Birthday, Good Friday,
    Memorial Day, Juneteenth, Independence Day, Labor Day, Thanksgiving
    and Christmas. Saturday holidays are observed the Friday before and
    Sunday holidays the Monday after, except New Year's Day on a Saturday,
    which NYSE does not observe. Unscheduled closures (mourning days,
    disasters) and early-close half days are out of scope: an early close
    still ends the session, so treating it as a full session only delays
    freshness by a few hours on those days — never the other way round.
    """

    def is_session(self, day: date) -> bool:
        return day.weekday() < 5 and day not in self._holidays(day.year)

    # ------------------------------------------------------- holidays --

    def _holidays(self, year: int) -> frozenset[date]:
        fixed = [
            _observed(date(year, 6, 19)),  # Juneteenth
            _observed(date(year, 7, 4)),  # Independence Day
            _observed(date(year, 12, 25)),  # Christmas
        ]
        new_year = _observed(date(year, 1, 1))
        if new_year is not None and new_year.year == year:
            fixed.append(new_year)
        floating = [
            _nth_weekday(year, 1, _calendar.MONDAY, 3),  # MLK Day
            _nth_weekday(year, 2, _calendar.MONDAY, 3),  # Washington's Birthday
            _easter_sunday(year) - timedelta(days=2),  # Good Friday
            _last_weekday(year, 5, _calendar.MONDAY),  # Memorial Day
            _nth_weekday(year, 9, _calendar.MONDAY, 1),  # Labor Day
            _nth_weekday(year, 11, _calendar.THURSDAY, 4),  # Thanksgiving
        ]
        return frozenset(d for d in [*fixed, *floating] if d is not None)


def _observed(holiday: date) -> date | None:
    """NYSE observation: Saturday -> Friday before, Sunday -> Monday after.

    A Saturday New Year's Day is not observed at all (the Friday before
    belongs to the previous year); callers drop the shifted date when its
    year changed.
    """
    if holiday.weekday() == 5:
        return holiday - timedelta(days=1)
    if holiday.weekday() == 6:
        return holiday + timedelta(days=1)
    return holiday


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    last = date(year, month, _calendar.monthrange(year, month)[1])
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _easter_sunday(year: int) -> date:
    """Gregorian Easter (Anonymous Gregorian algorithm), for Good Friday."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7  # noqa: E741 — canonical variable name
    m = (a + 11 * h + 19 * l) // 433
    month = (h + l - 7 * m + 90) // 25
    day = (h + l - 7 * m + 33 * month + 19) % 32
    return date(year, month, day)


# ====================================================== price (H2) ========


def latest_completed_session(
    as_of: datetime,
    policy: FreshnessPolicy,
    calendar: TradingCalendar | None = None,
) -> date:
    """The most recent session that has already closed at ``as_of``.

    ``as_of`` is converted to the policy timezone; a session counts as
    completed from its regular close time onward.
    """
    cal = calendar if calendar is not None else XNYSCalendar()
    local = as_of.astimezone(ZoneInfo(policy.timezone))
    close = time.fromisoformat(policy.price.session["close"])
    day = local.date()
    if cal.is_session(day) and local.time() >= close:
        return day
    return _previous_session(cal, day)


def price_status(
    session_date: date | None,
    as_of: datetime,
    policy: FreshnessPolicy,
    calendar: TradingCalendar | None = None,
) -> PriceStatus:
    """Freshness verdict for a close price (H2): OK, STALE or UNAVAILABLE.

    OK means the price belongs to one of the ``max_age_sessions`` most
    recently completed sessions. A date newer than the latest completed
    session (a partial session the provider leaked) is STALE as well — it
    is not data from a completed session. FETCH_FAILED is never returned
    here; provider errors are the fetcher's verdict, not a freshness one.
    """
    if session_date is None:
        return PriceStatus.UNAVAILABLE
    cal = calendar if calendar is not None else XNYSCalendar()
    allowed = latest_completed_session(as_of, policy, cal)
    for _ in range(policy.price.max_age_sessions):
        if session_date == allowed:
            return PriceStatus.OK
        allowed = _previous_session(cal, allowed)
    return PriceStatus.STALE


def _previous_session(calendar: TradingCalendar, day: date) -> date:
    """The last session strictly before ``day``."""
    for offset in range(1, _MAX_SESSION_WALK_DAYS + 1):
        candidate = day - timedelta(days=offset)
        if calendar.is_session(candidate):
            return candidate
    raise AssertionError(f"no session within {_MAX_SESSION_WALK_DAYS}d before {day}")


# ================================================= financials (H3) ========


class FormKind(StrEnum):
    """Which statutory deadline applies to a fiscal period."""

    QUARTERLY = "quarterly"  # 10-Q
    ANNUAL = "annual"  # 10-K


@dataclass(frozen=True)
class FiscalPeriodSpec:
    """One expected fiscal period of an instrument (H3 resolver output).

    ``period_end`` is the calendar month-end of the fiscal period; for
    52/53-week filers the real statement date may differ by up to
    ``period_end_tolerance_days`` (see :func:`period_end_matches`).
    ``available_from`` is the first date the policy may demand the filing:
    period end (plus the 52/53-week tolerance) + statutory deadline +
    processing grace.
    """

    label: str  # "FY2026-Q2" or "FY2026"
    form_kind: FormKind
    period_end: date
    available_from: date


def expected_financial_period(
    instrument: Instrument,
    as_of: date,
    policy: FreshnessPolicy,
) -> FiscalPeriodSpec:
    """The latest fiscal period whose filing should already be on EDGAR.

    Rubric H3: ``available_from <= as_of`` — a period whose statutory
    deadline (plus grace) has not passed yet is never demanded, so a filer
    can never be judged INSUFFICIENT for a filing it does not owe yet.
    Fiscal years are labelled by the calendar year of their end month
    (Apple's FY2026 ends September 2026, NVIDIA's FY2027 ends January 2027).
    """
    latest: FiscalPeriodSpec | None = None
    for spec in _enumerate_periods(instrument, as_of, policy):
        if spec.available_from <= as_of:
            latest = spec
    if latest is None:
        raise ValueError(
            f"no fiscal period of {instrument.ticker} is expected on EDGAR "
            f"as of {as_of} — as_of predates the enumerated fiscal years"
        )
    return latest


def period_end_matches(
    spec: FiscalPeriodSpec,
    actual_end: date,
    instrument: Instrument,
    policy: FreshnessPolicy,
) -> bool:
    """Does a reported XBRL period end date belong to ``spec``?

    Exact month-end match for calendar-quarter filers; within
    ``period_end_tolerance_days`` for 52/53-week filers, whose quarters end
    on a fixed weekday near month end.
    """
    if instrument.fiscal_calendar is FiscalCalendar.CALENDAR_QUARTER:
        return actual_end == spec.period_end
    tolerance = timedelta(days=policy.financials.period_end_tolerance_days)
    return abs(actual_end - spec.period_end) <= tolerance


def _enumerate_periods(
    instrument: Instrument,
    as_of: date,
    policy: FreshnessPolicy,
) -> list[FiscalPeriodSpec]:
    """Fiscal periods (Q1..Q3, FY) in chronological order around ``as_of``.

    Two fiscal years back and one forward always bracket the answer:
    ``available_from`` lags a period end by at most ~100 days, far less
    than a fiscal year.
    """
    deadlines = policy.financials.filing_deadline_days[
        instrument.sec_filer_category.value
    ]
    tolerance_days = (
        policy.financials.period_end_tolerance_days
        if instrument.fiscal_calendar is FiscalCalendar.WEEK_52_53
        else 0
    )
    grace = timedelta(days=policy.financials.processing_grace_days)
    fye_month = instrument.fiscal_year_end_month

    specs: list[FiscalPeriodSpec] = []
    for fiscal_year in range(as_of.year - 1, as_of.year + 2):
        for quarter in (1, 2, 3, 4):
            months_from_start = fye_month - 1 + 3 * quarter
            month = months_from_start % 12 + 1
            year = fiscal_year - 1 + months_from_start // 12
            period_end = date(year, month, _calendar.monthrange(year, month)[1])
            if quarter == 4:
                label, kind = f"FY{fiscal_year}", FormKind.ANNUAL
                deadline = timedelta(days=deadlines.annual)
            else:
                label, kind = f"FY{fiscal_year}-Q{quarter}", FormKind.QUARTERLY
                deadline = timedelta(days=deadlines.quarterly)
            available_from = (
                period_end + timedelta(days=tolerance_days) + deadline + grace
            )
            specs.append(FiscalPeriodSpec(label, kind, period_end, available_from))
    return specs

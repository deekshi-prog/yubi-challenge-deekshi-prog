"""Fixed-income market conventions, date arithmetic, and holiday calendars."""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum
from typing import FrozenSet, Iterable


class DayCountConvention(str, Enum):
    """Supported institutional day-count conventions."""

    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT_ISDA"
    ACT_ACT_ICMA = "ACT/ACT_ICMA"
    THIRTY_360_US = "30/360_US"
    THIRTY_E_360 = "30E/360"


class BusinessDayConvention(str, Enum):
    """Business day adjustment rules for non-business coupon/settlement dates."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class Frequency(int, Enum):
    """Coupon payment frequency per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @property
    def months_per_period(self) -> int:
        if self == Frequency.ZERO:
            raise ValueError("Zero-coupon frequency has no periodic interval.")
        return 12 // int(self.value)


class StubType(str, Enum):
    """Coupon schedule stub placement conventions."""

    AUTO_BACKWARD = "AUTO_BACKWARD"
    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class BondType(str, Enum):
    """Supported fixed-income instrument structures."""

    FIXED = "FIXED"
    ZERO_COUPON = "ZERO_COUPON"
    STEP_UP = "STEP_UP"
    AMORTIZING = "AMORTIZING"
    FLOATING = "FLOATING"


class Compounding(str, Enum):
    """Yield / discount curve compounding conventions."""

    CONTINUOUS = "CONTINUOUS"
    PERIODIC = "PERIODIC"


@dataclass(frozen=True)
class HolidayCalendar:
    """Deterministic business calendar supporting weekends and custom holidays."""

    name: str = "WEEKEND_ONLY"
    holidays: FrozenSet[date] = field(default_factory=frozenset)
    weekend_days: FrozenSet[int] = field(default_factory=lambda: frozenset({5, 6}))

    @classmethod
    def from_dates(cls, name: str, dates: Iterable[date]) -> "HolidayCalendar":
        return cls(name=name, holidays=frozenset(dates))

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend_days and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        """Adjust a calendar date according to the business day convention."""
        if convention == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if convention == BusinessDayConvention.FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.PRECEDING:
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur

        if convention == BusinessDayConvention.MODIFIED_FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        raise ValueError(f"Unsupported BusinessDayConvention: {convention}")


DEFAULT_CALENDAR = HolidayCalendar()


def days_in_month(year: int, month: int) -> int:
    """Return number of calendar days in the given year and month."""
    return calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if d is the last calendar day of its month."""
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int, preserve_eom: bool = True) -> date:
    """Add an integer number of months (positive or negative) deterministically."""
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, target_month_zero = divmod(total_months, 12)
    target_month = target_month_zero + 1
    max_day = days_in_month(target_year, target_month)
    if preserve_eom and is_end_of_month(d):
        target_day = max_day
    else:
        target_day = min(d.day, max_day)
    return date(target_year, target_month, target_day)

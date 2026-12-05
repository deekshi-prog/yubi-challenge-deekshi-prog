"""Institutional day-count fraction implementations (float64 and 50-digit Decimal)."""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal, localcontext
from typing import Optional

from .conventions import DayCountConvention, Frequency, add_months, is_end_of_month

DECIMAL_PRECISION = 50
_D360 = Decimal(360)
_D365 = Decimal(365)
_D366 = Decimal(366)
_D0 = Decimal(0)


def _year_days_decimal(year: int) -> Decimal:
    return _D366 if calendar.isleap(year) else _D365


def _thirty_360_us_days(d1: date, d2: date) -> int:
    y1, m1, day1 = d1.year, d1.month, d1.day
    y2, m2, day2 = d2.year, d2.month, d2.day

    feb_eom_1 = m1 == 2 and is_end_of_month(d1)
    feb_eom_2 = m2 == 2 and is_end_of_month(d2)

    if feb_eom_1 and feb_eom_2:
        day2 = 30
    if feb_eom_1:
        day1 = 30
    if day2 == 31 and day1 >= 30:
        day2 = 30
    if day1 == 31:
        day1 = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)


def _thirty_e_360_days(d1: date, d2: date) -> int:
    y1, m1, day1 = d1.year, d1.month, min(d1.day, 30)
    y2, m2, day2 = d2.year, d2.month, min(d2.day, 30)
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (day2 - day1)


def _act_act_isda_decimal(d1: date, d2: date) -> Decimal:
    if d1 == d2:
        return _D0
    if d1.year == d2.year:
        return Decimal((d2 - d1).days) / _year_days_decimal(d1.year)

    end_first = date(d1.year + 1, 1, 1)
    start_last = date(d2.year, 1, 1)
    part_first = Decimal((end_first - d1).days) / _year_days_decimal(d1.year)
    full_years = Decimal(d2.year - d1.year - 1)
    part_last = Decimal((d2 - start_last).days) / _year_days_decimal(d2.year)
    return part_first + full_years + part_last


def _act_act_icma_decimal(
    d1: date,
    d2: date,
    ref_start: Optional[date],
    ref_end: Optional[date],
    frequency: Frequency,
) -> Decimal:
    if d1 == d2:
        return _D0
    if frequency == Frequency.ZERO:
        # Zero-coupon instruments have no coupon period; fall back to ACT/ACT ISDA.
        return _act_act_isda_decimal(d1, d2)

    freq_d = Decimal(int(frequency.value))
    months = frequency.months_per_period

    if ref_start is not None and ref_end is not None:
        if ref_end <= ref_start:
            raise ValueError("ICMA reference period requires ref_end > ref_start.")
        if d1 >= ref_start and d2 <= ref_end:
            period_days = Decimal((ref_end - ref_start).days)
            return Decimal((d2 - d1).days) / (freq_d * period_days)

    # Multi-period ICMA Rule 251: step regular notional coupon periods from anchor to avoid day drift.
    total = _D0
    anchor = ref_start if (ref_start is not None and ref_start <= d1) else d1
    step = 1
    cur_start = anchor
    cur_end = (
        ref_end
        if (ref_end is not None and anchor == ref_start and ref_end > anchor)
        else add_months(anchor, months)
    )

    while cur_end < d2:
        overlap_start = max(d1, cur_start)
        overlap_end = min(d2, cur_end)
        if overlap_end > overlap_start:
            period_days = Decimal((cur_end - cur_start).days)
            total += Decimal((overlap_end - overlap_start).days) / (freq_d * period_days)
        step += 1
        cur_start = cur_end
        cur_end = add_months(anchor, step * months)

    overlap_start = max(d1, cur_start)
    overlap_end = min(d2, cur_end)
    if overlap_end > overlap_start:
        period_days = Decimal((cur_end - cur_start).days)
        total += Decimal((overlap_end - overlap_start).days) / (freq_d * period_days)
    return total


def year_fraction_decimal(
    start: date,
    end: date,
    convention: DayCountConvention,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
) -> Decimal:
    """Compute exact year fraction between two dates using 50-digit Decimal arithmetic."""
    if end < start:
        return -year_fraction_decimal(end, start, convention, ref_start, ref_end, frequency)
    if end == start:
        return _D0

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        if convention == DayCountConvention.ACT_360:
            return Decimal((end - start).days) / _D360
        if convention == DayCountConvention.ACT_365F:
            return Decimal((end - start).days) / _D365
        if convention == DayCountConvention.ACT_ACT_ISDA:
            return _act_act_isda_decimal(start, end)
        if convention == DayCountConvention.ACT_ACT_ICMA:
            return _act_act_icma_decimal(start, end, ref_start, ref_end, frequency)
        if convention == DayCountConvention.THIRTY_360_US:
            return Decimal(_thirty_360_us_days(start, end)) / _D360
        if convention == DayCountConvention.THIRTY_E_360:
            return Decimal(_thirty_e_360_days(start, end)) / _D360

    raise ValueError(f"Unsupported DayCountConvention: {convention}")


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    ref_start: Optional[date] = None,
    ref_end: Optional[date] = None,
    frequency: Frequency = Frequency.SEMI_ANNUAL,
) -> float:
    """Compute float64 year fraction between two dates."""
    return float(
        year_fraction_decimal(
            start=start,
            end=end,
            convention=convention,
            ref_start=ref_start,
            ref_end=ref_end,
            frequency=frequency,
        )
    )

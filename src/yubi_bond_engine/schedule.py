"""Deterministic fixed-income cash-flow schedule and accrued interest engine."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, localcontext
from typing import List, Optional, Tuple

from .conventions import (
    DEFAULT_CALENDAR,
    BondType,
    DayCountConvention,
    Frequency,
    HolidayCalendar,
    StubType,
    add_months,
    is_end_of_month,
)
from .day_count import DECIMAL_PRECISION, year_fraction_decimal
from .market_data import YieldCurve
from .term_sheet import BondTermSheet


@dataclass(frozen=True)
class CashFlowPeriod:
    """Single accrual and payment period in a bond schedule."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    year_fraction: Decimal
    coupon_rate: Decimal
    outstanding_principal: Decimal
    coupon_amount: Decimal
    principal_redemption: Decimal

    @property
    def total_cash_flow(self) -> Decimal:
        return self.coupon_amount + self.principal_redemption


@dataclass(frozen=True)
class CashFlowSchedule:
    """Complete deterministic schedule and settlement-aware accrued interest."""

    term_sheet: BondTermSheet
    periods: Tuple[CashFlowPeriod, ...]
    settlement_date: date
    accrued_interest: Decimal
    is_ex_dividend: bool

    def future_periods(self) -> Tuple[CashFlowPeriod, ...]:
        """Return periods whose cash flows belong to the buyer at settlement_date."""
        active_idx: Optional[int] = None
        for idx, p in enumerate(self.periods):
            if p.accrual_start <= self.settlement_date < p.accrual_end:
                active_idx = idx
                break

        result: List[CashFlowPeriod] = []
        for idx, p in enumerate(self.periods):
            if p.payment_date <= self.settlement_date:
                continue
            if self.is_ex_dividend and active_idx is not None and idx == active_idx:
                # Ex-dividend buyer forfeits upcoming coupon, but still receives principal if any.
                if p.principal_redemption > Decimal(0):
                    result.append(
                        CashFlowPeriod(
                            period_index=p.period_index,
                            accrual_start=p.accrual_start,
                            accrual_end=p.accrual_end,
                            payment_date=p.payment_date,
                            ref_start=p.ref_start,
                            ref_end=p.ref_end,
                            year_fraction=p.year_fraction,
                            coupon_rate=p.coupon_rate,
                            outstanding_principal=p.outstanding_principal,
                            coupon_amount=Decimal(0),
                            principal_redemption=p.principal_redemption,
                        )
                    )
                continue
            result.append(p)
        return tuple(result)


def _generate_unadjusted_dates(term: BondTermSheet) -> List[Tuple[date, date, date, date]]:
    """Generate (accrual_start, accrual_end, ref_start, ref_end) unadjusted period tuples."""
    dated = term.effective_dated_date
    maturity = term.maturity_date

    if term.bond_type == BondType.ZERO_COUPON or term.frequency == Frequency.ZERO:
        return [(dated, maturity, dated, maturity)]

    months = term.frequency.months_per_period
    stub = term.stub_type

    if stub in (StubType.AUTO_BACKWARD, StubType.SHORT_FIRST, StubType.LONG_FIRST):
        anchor = term.penultimate_coupon_date or maturity
        preserve_eom = term.end_of_month and is_end_of_month(anchor)
        dates_rev: List[date] = []
        if term.penultimate_coupon_date is not None:
            dates_rev.append(maturity)
        dates_rev.append(anchor)

        stop_date = term.first_coupon_date or dated
        step = 1
        while True:
            prev_dt = add_months(anchor, -step * months, preserve_eom=preserve_eom)
            if prev_dt <= stop_date:
                break
            dates_rev.append(prev_dt)
            step += 1

        if term.first_coupon_date is not None and term.first_coupon_date > dated:
            if dates_rev[-1] != term.first_coupon_date:
                dates_rev.append(term.first_coupon_date)
        if dates_rev[-1] != dated:
            dates_rev.append(dated)

        boundaries = list(reversed(dates_rev))

        if stub == StubType.LONG_FIRST and len(boundaries) >= 3:
            expected_prev = add_months(boundaries[1], -months, preserve_eom=preserve_eom)
            if boundaries[0] > expected_prev:
                boundaries.pop(1)

        periods: List[Tuple[date, date, date, date]] = []
        for i in range(len(boundaries) - 1):
            s, e = boundaries[i], boundaries[i + 1]
            if i == 0 and s > add_months(e, -months, preserve_eom=preserve_eom):
                # Short first stub: notional ICMA reference period ends at e
                ref_s = add_months(e, -months, preserve_eom=preserve_eom)
                ref_e = e
            elif i == len(boundaries) - 2 and term.penultimate_coupon_date is not None:
                ref_s = s
                ref_e = add_months(s, months, preserve_eom=preserve_eom)
            else:
                ref_s, ref_e = s, e
            periods.append((s, e, ref_s, ref_e))
        return periods

    # Forward schedule generation (SHORT_LAST / LONG_LAST)
    anchor = term.first_coupon_date or dated
    preserve_eom = term.end_of_month and is_end_of_month(anchor)
    boundaries = [dated]
    if term.first_coupon_date is not None and term.first_coupon_date > dated:
        boundaries.append(term.first_coupon_date)

    stop_date = term.penultimate_coupon_date or maturity
    step = 1
    while True:
        next_dt = add_months(anchor, step * months, preserve_eom=preserve_eom)
        if next_dt >= stop_date:
            break
        boundaries.append(next_dt)
        step += 1

    if term.penultimate_coupon_date is not None and boundaries[-1] != term.penultimate_coupon_date:
        boundaries.append(term.penultimate_coupon_date)
    if boundaries[-1] != maturity:
        boundaries.append(maturity)

    if stub == StubType.LONG_LAST and len(boundaries) >= 3:
        expected_next = add_months(boundaries[-2], months, preserve_eom=preserve_eom)
        if boundaries[-1] < expected_next:
            boundaries.pop(-2)

    periods = []
    for i in range(len(boundaries) - 1):
        s, e = boundaries[i], boundaries[i + 1]
        if i == len(boundaries) - 2 and e < add_months(s, months, preserve_eom=preserve_eom):
            ref_s = s
            ref_e = add_months(s, months, preserve_eom=preserve_eom)
        else:
            ref_s, ref_e = s, e
        periods.append((s, e, ref_s, ref_e))
    return periods


def _resolve_period_coupon_rate(
    term: BondTermSheet,
    accrual_start: date,
    accrual_end: date,
    settlement_date: date,
    valuation_date: date,
    forward_curve: Optional[YieldCurve],
) -> Decimal:
    """Resolve annualized coupon rate for a given period."""
    if term.bond_type == BondType.ZERO_COUPON:
        return Decimal(0)

    if term.bond_type == BondType.STEP_UP and term.step_up_schedule:
        active_rate = term.coupon_rate
        for eff_dt, new_rate in term.step_up_schedule:
            if eff_dt <= accrual_start:
                active_rate = new_rate
            else:
                break
        return Decimal(str(active_rate))

    if term.bond_type == BondType.FLOATING:
        if forward_curve is not None and accrual_end > settlement_date:
            t1 = max(0.0, (accrual_start - valuation_date).days / 365.0)
            t2 = max(t1 + 1.0 / 365.0, (accrual_end - valuation_date).days / 365.0)
            fwd = forward_curve.forward_rate(t1, t2)
            rate = fwd + term.floating_spread_bps * 1e-4
        else:
            rate = term.coupon_rate + term.floating_spread_bps * 1e-4
        if term.floating_floor is not None:
            rate = max(rate, term.floating_floor)
        if term.floating_cap is not None:
            rate = min(rate, term.floating_cap)
        return Decimal(str(rate))

    return Decimal(str(term.coupon_rate))


def build_schedule(
    term: BondTermSheet,
    settlement_date: date,
    calendar: HolidayCalendar = DEFAULT_CALENDAR,
    forward_curve: Optional[YieldCurve] = None,
    valuation_date: Optional[date] = None,
) -> CashFlowSchedule:
    """Construct the deterministic cash-flow schedule and accrued interest at settlement."""
    if settlement_date < term.issue_date:
        raise ValueError("settlement_date cannot precede issue_date.")
    if settlement_date > term.maturity_date:
        raise ValueError("settlement_date cannot be after maturity_date.")

    val_dt = valuation_date or settlement_date
    raw_periods = _generate_unadjusted_dates(term)

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        face_d = Decimal(str(term.face_value))
        redemption_mult = Decimal(str(term.redemption_price)) / Decimal(100)
        remaining_notional = face_d

        # Track cumulative scheduled amortization fractions
        amort_entries = list(term.amortization_schedule)
        amort_cursor = 0

        periods: List[CashFlowPeriod] = []
        n_periods = len(raw_periods)

        for idx, (acc_start, acc_end, ref_start, ref_end) in enumerate(raw_periods):
            pay_date = calendar.adjust(acc_end, term.business_day_convention)
            yf = year_fraction_decimal(
                start=acc_start,
                end=acc_end,
                convention=term.day_count,
                ref_start=ref_start,
                ref_end=ref_end,
                frequency=term.frequency,
            )
            c_rate = _resolve_period_coupon_rate(
                term=term,
                accrual_start=acc_start,
                accrual_end=acc_end,
                settlement_date=settlement_date,
                valuation_date=val_dt,
                forward_curve=forward_curve,
            )
            coupon_amt = remaining_notional * c_rate * yf

            # Determine principal redemption during this period
            period_amort = Decimal(0)
            while amort_cursor < len(amort_entries):
                a_dt, a_frac = amort_entries[amort_cursor]
                if a_dt <= acc_end:
                    period_amort += face_d * Decimal(str(a_frac)) * redemption_mult
                    amort_cursor += 1
                else:
                    break

            if idx == n_periods - 1:
                # Final maturity pays all remaining principal scaled by redemption price
                principal_redemption = remaining_notional * redemption_mult
                remaining_after = Decimal(0)
            else:
                # Cap intermediate amortization so remaining_notional never goes negative
                max_redeem = remaining_notional * redemption_mult
                principal_redemption = min(period_amort, max_redeem)
                # Reduce remaining_notional in face terms
                principal_face_retired = principal_redemption / redemption_mult
                remaining_after = max(Decimal(0), remaining_notional - principal_face_retired)

            periods.append(
                CashFlowPeriod(
                    period_index=idx,
                    accrual_start=acc_start,
                    accrual_end=acc_end,
                    payment_date=pay_date,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    year_fraction=yf,
                    coupon_rate=c_rate,
                    outstanding_principal=remaining_notional,
                    coupon_amount=coupon_amt,
                    principal_redemption=principal_redemption,
                )
            )
            remaining_notional = remaining_after

        accrued, is_ex_div = _compute_accrued_interest(term, periods, settlement_date)

    return CashFlowSchedule(
        term_sheet=term,
        periods=tuple(periods),
        settlement_date=settlement_date,
        accrued_interest=accrued,
        is_ex_dividend=is_ex_div,
    )


def _compute_accrued_interest(
    term: BondTermSheet,
    periods: List[CashFlowPeriod],
    settlement_date: date,
) -> Tuple[Decimal, bool]:
    """Compute exact accrued interest and ex-dividend flag at settlement_date."""
    if term.bond_type == BondType.ZERO_COUPON or settlement_date == term.maturity_date:
        return Decimal(0), False

    if settlement_date <= term.effective_dated_date:
        return Decimal(0), False

    active: Optional[CashFlowPeriod] = None
    for p in periods:
        if p.accrual_start <= settlement_date < p.accrual_end:
            active = p
            break

    if active is None:
        return Decimal(0), False

    if term.ex_dividend_days > 0:
        ex_div_cutoff = active.payment_date - timedelta(days=term.ex_dividend_days)
        if settlement_date >= ex_div_cutoff:
            rem_yf = year_fraction_decimal(
                start=settlement_date,
                end=active.accrual_end,
                convention=term.day_count,
                ref_start=active.ref_start,
                ref_end=active.ref_end,
                frequency=term.frequency,
            )
            if term.day_count == DayCountConvention.ACT_ACT_ICMA and active.year_fraction > 0:
                neg_accrued = -active.coupon_amount * (rem_yf / active.year_fraction)
            else:
                neg_accrued = -active.outstanding_principal * active.coupon_rate * rem_yf
            return neg_accrued, True

    if settlement_date == active.accrual_start:
        return Decimal(0), False

    acc_yf = year_fraction_decimal(
        start=active.accrual_start,
        end=settlement_date,
        convention=term.day_count,
        ref_start=active.ref_start,
        ref_end=active.ref_end,
        frequency=term.frequency,
    )
    if term.day_count == DayCountConvention.ACT_ACT_ICMA and active.year_fraction > 0:
        accrued = active.coupon_amount * (acc_yf / active.year_fraction)
    else:
        accrued = active.outstanding_principal * active.coupon_rate * acc_yf
    return accrued, False

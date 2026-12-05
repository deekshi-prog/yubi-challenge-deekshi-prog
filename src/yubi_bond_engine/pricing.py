"""Deterministic bond pricing, YTM/Z-spread solvers, and risk analytics (Decimal + float64)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from typing import List, Optional, Tuple

from .conventions import DEFAULT_CALENDAR, BondType, DayCountConvention, Frequency, HolidayCalendar
from .day_count import DECIMAL_PRECISION, year_fraction_decimal
from .market_data import MarketSnapshot, YieldCurve
from .schedule import CashFlowPeriod, CashFlowSchedule, build_schedule
from .term_sheet import BondTermSheet


@dataclass(frozen=True)
class BondValuationResult:
    """Complete valuation and risk output for a single bond."""

    bond_id: str
    settlement_date: date
    clean_price: float
    dirty_price: float
    accrued_interest: float
    ytm: float
    macaulay_duration: float
    modified_duration: float
    dv01: float
    convexity: float
    z_spread_bps: Optional[float] = None
    is_ex_dividend: bool = False
    clean_price_per_100: float = 0.0
    dirty_price_per_100: float = 0.0


def _compounding_frequency(term: BondTermSheet) -> int:
    if term.bond_type == BondType.ZERO_COUPON or term.frequency == Frequency.ZERO:
        return 2  # Standard semi-annual street convention for zero-coupon YTM
    return int(term.frequency.value)


def _cash_flow_schedule_times_decimal(
    schedule: CashFlowSchedule,
) -> List[Tuple[Decimal, Decimal, CashFlowPeriod]]:
    """Compute (time_in_years_from_settlement, total_cash_flow, period) for future flows."""
    term = schedule.term_sheet
    settle = schedule.settlement_date
    periods = schedule.periods
    if not periods:
        return []

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        # Map period_index -> cumulative year fraction from settlement_date
        cum_t: dict[int, Decimal] = {}
        running = Decimal(0)
        started = False

        for p in periods:
            if p.accrual_end <= settle:
                continue
            if not started:
                started = True
                if settle <= p.accrual_start:
                    running = year_fraction_decimal(
                        settle, p.accrual_start, term.day_count, p.ref_start, p.ref_end, term.frequency
                    )
                    running += p.year_fraction
                else:
                    rem = year_fraction_decimal(
                        settle, p.accrual_end, term.day_count, p.ref_start, p.ref_end, term.frequency
                    )
                    running = rem
            else:
                running += p.year_fraction
            cum_t[p.period_index] = running

        flows: List[Tuple[Decimal, Decimal, CashFlowPeriod]] = []
        for p in schedule.future_periods():
            t = cum_t.get(p.period_index)
            if t is None:
                t = year_fraction_decimal(
                    settle, p.accrual_end, term.day_count, p.ref_start, p.ref_end, term.frequency
                )
            cf = p.total_cash_flow
            if cf != Decimal(0):
                flows.append((t, cf, p))
        return flows


def _pow_decimal(base: Decimal, exp: Decimal) -> Decimal:
    """Compute base**exp with 50-digit precision using exp(exp * ln(base))."""
    if base <= Decimal(0):
        raise ValueError("Discount base must be strictly positive.")
    return (exp * base.ln()).exp()


class DecimalPricingEngine:
    """50-digit arbitrary-precision Decimal reference engine for parity verification."""

    @staticmethod
    def price_from_yield_decimal(
        schedule: CashFlowSchedule,
        ytm: Decimal,
    ) -> Tuple[Decimal, Decimal, Decimal]:
        """Return (clean_price, dirty_price, accrued_interest) as high-precision Decimals."""
        flows = _cash_flow_schedule_times_decimal(schedule)
        m = Decimal(_compounding_frequency(schedule.term_sheet))

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            base = Decimal(1) + (ytm / m)
            if base <= Decimal(0):
                raise ValueError(f"Yield {ytm} violates compounding domain 1 + y/m > 0.")
            dirty = Decimal(0)
            for t, cf, _ in flows:
                df = _pow_decimal(base, -m * t)
                dirty += cf * df
            accrued = schedule.accrued_interest
            clean = dirty - accrued
            return clean, dirty, accrued

    @staticmethod
    def solve_ytm_decimal(
        schedule: CashFlowSchedule,
        target_clean_price: Decimal,
        tol: Decimal = Decimal("1e-22"),
        max_iter: int = 120,
    ) -> Decimal:
        """Solve YTM to 22+ decimal digits using safeguarded Newton-Raphson + bisection."""
        flows = _cash_flow_schedule_times_decimal(schedule)
        if not flows:
            raise ValueError("Cannot solve YTM on schedule with no future cash flows.")

        m = Decimal(_compounding_frequency(schedule.term_sheet))
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            target_dirty = target_clean_price + schedule.accrued_interest
            if target_dirty <= Decimal(0):
                raise ValueError("Target dirty price must be strictly positive.")

            def f_and_df(y: Decimal) -> Tuple[Decimal, Decimal]:
                base = Decimal(1) + y / m
                val = -target_dirty
                deriv = Decimal(0)
                for t, cf, _ in flows:
                    df = _pow_decimal(base, -m * t)
                    val += cf * df
                    deriv -= t * cf * df / base
                return val, deriv

            lo = -m + Decimal("0.01")
            hi = Decimal("5.0")
            f_lo, _ = f_and_df(lo)
            f_hi, _ = f_and_df(hi)
            while f_hi > Decimal(0) and hi < Decimal("50.0"):
                hi *= Decimal(2)
                f_hi, _ = f_and_df(hi)
            if f_lo * f_hi > Decimal(0):
                raise ValueError("Target price lies outside valid YTM bracket.")

            y = Decimal(str(schedule.term_sheet.coupon_rate))
            if y <= lo or y >= hi:
                y = (lo + hi) / Decimal(2)

            for _ in range(max_iter):
                f_val, df_val = f_and_df(y)
                if abs(f_val) <= tol:
                    return y
                if f_val > Decimal(0):
                    lo = y
                else:
                    hi = y
                # Safeguarded Newton step
                if df_val != Decimal(0):
                    cand = y - f_val / df_val
                else:
                    cand = (lo + hi) / Decimal(2)
                if lo < cand < hi:
                    y = cand
                else:
                    y = (lo + hi) / Decimal(2)
                if abs(hi - lo) <= tol:
                    return (lo + hi) / Decimal(2)
            return y


class AnalyticalPricingEngine:
    """Fast deterministic float64 pricing, YTM, Z-spread, and risk analytics engine."""

    def __init__(self, calendar: HolidayCalendar = DEFAULT_CALENDAR) -> None:
        self.calendar = calendar

    @staticmethod
    def _extract_float_flows(
        schedule: CashFlowSchedule,
    ) -> List[Tuple[float, float, float]]:
        """Return list of (ytm_time_years, curve_time_years, cash_flow)."""
        dec_flows = _cash_flow_schedule_times_decimal(schedule)
        settle = schedule.settlement_date
        out: List[Tuple[float, float, float]] = []
        for t_dec, cf_dec, period in dec_flows:
            curve_t = max(0.0, (period.payment_date - settle).days / 365.0)
            out.append((float(t_dec), curve_t, float(cf_dec)))
        return out

    @staticmethod
    def _price_and_risk_from_flows(
        flows: List[Tuple[float, float, float]],
        accrued: float,
        face_value: float,
        m: int,
        ytm: float,
    ) -> Tuple[float, float, float, float, float, float]:
        """Compute (clean, dirty, mac_dur, mod_dur, dv01, convexity) at a given YTM."""
        base = 1.0 + ytm / m
        if base <= 0.0:
            raise ValueError(f"Yield {ytm} violates 1 + y/m > 0.")

        dirty = 0.0
        weighted_t = 0.0
        d2p = 0.0
        for t, _, cf in flows:
            df = base ** (-m * t)
            pv = cf * df
            dirty += pv
            weighted_t += t * pv
            d2p += t * (t + 1.0 / m) * pv

        clean = dirty - accrued
        if dirty <= 0.0:
            return clean, dirty, 0.0, 0.0, 0.0, 0.0

        mac_dur = weighted_t / dirty
        mod_dur = mac_dur / base
        dv01 = (dirty * mod_dur) * 1e-4
        convexity = (d2p / (base * base)) / dirty
        return clean, dirty, mac_dur, mod_dur, dv01, convexity

    @staticmethod
    def solve_ytm_from_flows(
        flows: List[Tuple[float, float, float]],
        target_dirty: float,
        m: int,
        initial_guess: float = 0.06,
        tol: float = 1e-12,
        max_iter: int = 100,
    ) -> float:
        """Safeguarded Newton-Raphson + Brent-style bisection fallback."""
        if not flows:
            raise ValueError("Cannot solve YTM with no future cash flows.")
        if target_dirty <= 0.0:
            raise ValueError("Target dirty price must be strictly positive.")

        def f_and_df(y: float) -> Tuple[float, float]:
            base = 1.0 + y / m
            inv_base = 1.0 / base
            val = -target_dirty
            deriv = 0.0
            for t, _, cf in flows:
                df = base ** (-m * t)
                pv = cf * df
                val += pv
                deriv -= t * pv * inv_base
            return val, deriv

        lo = -m + 0.005
        hi = 5.0
        f_lo, _ = f_and_df(lo)
        f_hi, _ = f_and_df(hi)
        while f_hi > 0.0 and hi < 100.0:
            hi *= 2.0
            f_hi, _ = f_and_df(hi)
        if f_lo * f_hi > 0.0:
            raise ValueError("Target price outside solvable YTM bracket.")

        y = initial_guess if lo < initial_guess < hi else 0.5 * (lo + hi)
        prev_step = abs(hi - lo)

        for _ in range(max_iter):
            f_val, df_val = f_and_df(y)
            if abs(f_val) <= tol:
                return y
            if f_val > 0.0:
                lo = y
            else:
                hi = y

            use_newton = False
            if df_val != 0.0 and math.isfinite(df_val):
                cand = y - f_val / df_val
                if lo < cand < hi and abs(cand - y) < 0.75 * prev_step:
                    prev_step = abs(cand - y)
                    y = cand
                    use_newton = True
            if not use_newton:
                mid = 0.5 * (lo + hi)
                prev_step = abs(mid - y)
                y = mid

            if abs(hi - lo) <= tol:
                return 0.5 * (lo + hi)
        return y

    @staticmethod
    def price_from_curve_flows(
        flows: List[Tuple[float, float, float]],
        curve: YieldCurve,
        z_spread: float = 0.0,
    ) -> float:
        """Compute dirty price by discounting each cash flow on a YieldCurve + Z-spread."""
        dirty = 0.0
        for _, curve_t, cf in flows:
            df = curve.discount_factor(curve_t)
            if z_spread != 0.0:
                df *= math.exp(-z_spread * curve_t)
            dirty += cf * df
        return dirty

    @staticmethod
    def solve_z_spread_from_flows(
        flows: List[Tuple[float, float, float]],
        curve: YieldCurve,
        target_dirty: float,
        tol: float = 1e-12,
        max_iter: int = 100,
    ) -> float:
        """Solve continuous Z-spread (decimal) matching target dirty price on the curve."""
        if target_dirty <= 0.0:
            raise ValueError("Target dirty price must be strictly positive.")

        def f_and_df(z: float) -> Tuple[float, float]:
            val = -target_dirty
            deriv = 0.0
            for _, curve_t, cf in flows:
                df = curve.discount_factor(curve_t) * math.exp(-z * curve_t)
                pv = cf * df
                val += pv
                deriv -= curve_t * pv
            return val, deriv

        lo, hi = -0.50, 2.00
        f_lo, _ = f_and_df(lo)
        f_hi, _ = f_and_df(hi)
        while f_hi > 0.0 and hi < 10.0:
            hi *= 2.0
            f_hi, _ = f_and_df(hi)
        if f_lo * f_hi > 0.0:
            raise ValueError("Target dirty price outside solvable Z-spread range.")

        z = 0.0 if lo < 0.0 < hi else 0.5 * (lo + hi)
        for _ in range(max_iter):
            f_val, df_val = f_and_df(z)
            if abs(f_val) <= tol:
                return z
            if f_val > 0.0:
                lo = z
            else:
                hi = z
            cand = z - f_val / df_val if df_val != 0.0 else 0.5 * (lo + hi)
            z = cand if lo < cand < hi else 0.5 * (lo + hi)
            if abs(hi - lo) <= tol:
                return 0.5 * (lo + hi)
        return z

    def price_from_yield(
        self,
        term: BondTermSheet,
        settlement_date: date,
        ytm: float,
        forward_curve: Optional[YieldCurve] = None,
    ) -> BondValuationResult:
        """Price a bond deterministically from a given Yield-to-Maturity."""
        sched = build_schedule(
            term=term,
            settlement_date=settlement_date,
            calendar=self.calendar,
            forward_curve=forward_curve,
            valuation_date=settlement_date,
        )
        flows = self._extract_float_flows(sched)
        accrued = float(sched.accrued_interest)
        m = _compounding_frequency(term)
        clean, dirty, mac_d, mod_d, dv01, conv = self._price_and_risk_from_flows(
            flows, accrued, term.face_value, m, ytm
        )
        scale = 100.0 / term.face_value
        return BondValuationResult(
            bond_id=term.bond_id,
            settlement_date=settlement_date,
            clean_price=clean,
            dirty_price=dirty,
            accrued_interest=accrued,
            ytm=ytm,
            macaulay_duration=mac_d,
            modified_duration=mod_d,
            dv01=dv01,
            convexity=conv,
            z_spread_bps=None,
            is_ex_dividend=sched.is_ex_dividend,
            clean_price_per_100=clean * scale,
            dirty_price_per_100=dirty * scale,
        )

    def price_from_market(
        self,
        term: BondTermSheet,
        market: MarketSnapshot,
        settlement_date: Optional[date] = None,
        extra_spread_bps: float = 0.0,
    ) -> BondValuationResult:
        """Price a bond off the market discount curve + credit spread (+ optional Z-spread)."""
        settle = settlement_date or market.valuation_date
        sched = build_schedule(
            term=term,
            settlement_date=settle,
            calendar=self.calendar,
            forward_curve=market.forward_curve,
            valuation_date=market.valuation_date,
        )
        flows = self._extract_float_flows(sched)
        accrued = float(sched.accrued_interest)
        rating_spread = market.spread_for_rating(term.rating)
        total_z = rating_spread + extra_spread_bps * 1e-4

        dirty = self.price_from_curve_flows(flows, market.discount_curve, z_spread=total_z)
        clean = dirty - accrued
        m = _compounding_frequency(term)
        guess = term.coupon_rate if term.coupon_rate > 0.0 else market.discount_curve.zero_rates[0]
        ytm = self.solve_ytm_from_flows(flows, dirty, m, initial_guess=guess)
        _, _, mac_d, mod_d, dv01, conv = self._price_and_risk_from_flows(
            flows, accrued, term.face_value, m, ytm
        )
        scale = 100.0 / term.face_value
        return BondValuationResult(
            bond_id=term.bond_id,
            settlement_date=settle,
            clean_price=clean,
            dirty_price=dirty,
            accrued_interest=accrued,
            ytm=ytm,
            macaulay_duration=mac_d,
            modified_duration=mod_d,
            dv01=dv01,
            convexity=conv,
            z_spread_bps=total_z * 1e4,
            is_ex_dividend=sched.is_ex_dividend,
            clean_price_per_100=clean * scale,
            dirty_price_per_100=dirty * scale,
        )

    def analytics_from_clean_price(
        self,
        term: BondTermSheet,
        settlement_date: date,
        clean_price: float,
        market: Optional[MarketSnapshot] = None,
    ) -> BondValuationResult:
        """Invert a quoted clean price into dirty price, YTM, duration, convexity, and Z-spread."""
        sched = build_schedule(
            term=term,
            settlement_date=settlement_date,
            calendar=self.calendar,
            forward_curve=market.forward_curve if market else None,
            valuation_date=market.valuation_date if market else settlement_date,
        )
        flows = self._extract_float_flows(sched)
        accrued = float(sched.accrued_interest)
        dirty = clean_price + accrued
        m = _compounding_frequency(term)
        guess = term.coupon_rate if term.coupon_rate > 0.0 else 0.06
        ytm = self.solve_ytm_from_flows(flows, dirty, m, initial_guess=guess)
        _, _, mac_d, mod_d, dv01, conv = self._price_and_risk_from_flows(
            flows, accrued, term.face_value, m, ytm
        )
        z_bps: Optional[float] = None
        if market is not None:
            z_bps = self.solve_z_spread_from_flows(flows, market.discount_curve, dirty) * 1e4

        scale = 100.0 / term.face_value
        return BondValuationResult(
            bond_id=term.bond_id,
            settlement_date=settlement_date,
            clean_price=clean_price,
            dirty_price=dirty,
            accrued_interest=accrued,
            ytm=ytm,
            macaulay_duration=mac_d,
            modified_duration=mod_d,
            dv01=dv01,
            convexity=conv,
            z_spread_bps=z_bps,
            is_ex_dividend=sched.is_ex_dividend,
            clean_price_per_100=clean_price * scale,
            dirty_price_per_100=dirty * scale,
        )

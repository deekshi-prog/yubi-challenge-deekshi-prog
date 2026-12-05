"""High-throughput vectorized batch pricing, YTM solver, and latency profiler."""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Dict, List, Optional, Sequence

import numpy as np

from .conventions import (
    DEFAULT_CALENDAR,
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    HolidayCalendar,
    StubType,
)
from .market_data import MarketSnapshot
from .pricing import AnalyticalPricingEngine, _compounding_frequency
from .schedule import build_schedule
from .term_sheet import BondTermSheet


@dataclass(frozen=True)
class CompiledBondBatch:
    """Padded vectorized representation of N heterogeneous bond cash-flow schedules."""

    bond_ids: Tuple_str
    times_ytm: np.ndarray        # shape (N, M)
    times_curve: np.ndarray      # shape (N, M)
    cashflows: np.ndarray        # shape (N, M)
    valid_mask: np.ndarray       # shape (N, M) bool
    accrued: np.ndarray          # shape (N,)
    freqs: np.ndarray            # shape (N,)
    rating_spreads: np.ndarray   # shape (N,) decimal
    initial_guesses: np.ndarray  # shape (N,)
    compile_time_ms: float


Tuple_str = tuple[str, ...]


@dataclass(frozen=True)
class BatchValuationOutput:
    """Vectorized valuation and risk metrics for N bonds."""

    bond_ids: tuple[str, ...]
    clean_prices: np.ndarray
    dirty_prices: np.ndarray
    accrued_interest: np.ndarray
    ytms: np.ndarray
    macaulay_durations: np.ndarray
    modified_durations: np.ndarray
    dv01s: np.ndarray
    convexities: np.ndarray
    compile_time_ms: float
    market_price_time_ms: float
    ytm_solve_time_ms: float
    total_reprice_time_ms: float
    throughput_bonds_per_sec: float


class VectorizedBatchEngine:
    """SIMD-vectorized NumPy engine for high-throughput portfolio pricing & risk."""

    def __init__(self, calendar: HolidayCalendar = DEFAULT_CALENDAR) -> None:
        self.calendar = calendar

    def compile_batch(
        self,
        terms: Sequence[BondTermSheet],
        market: MarketSnapshot,
        settlement_date: Optional[date] = None,
    ) -> CompiledBondBatch:
        """Compile N heterogeneous term sheets into contiguous float64 matrices."""
        t0 = time.perf_counter()
        settle = settlement_date or market.valuation_date
        n = len(terms)
        if n == 0:
            raise ValueError("Cannot compile empty bond batch.")

        all_flows: List[List[tuple[float, float, float]]] = []
        accrued_arr = np.zeros(n, dtype=np.float64)
        freqs_arr = np.zeros(n, dtype=np.float64)
        spreads_arr = np.zeros(n, dtype=np.float64)
        guess_arr = np.zeros(n, dtype=np.float64)
        bond_ids: List[str] = []
        max_len = 1

        for idx, term in enumerate(terms):
            sched = build_schedule(
                term=term,
                settlement_date=settle,
                calendar=self.calendar,
                forward_curve=market.forward_curve,
                valuation_date=market.valuation_date,
            )
            flows = AnalyticalPricingEngine._extract_float_flows(sched)
            all_flows.append(flows)
            max_len = max(max_len, len(flows))
            accrued_arr[idx] = float(sched.accrued_interest)
            freqs_arr[idx] = float(_compounding_frequency(term))
            spreads_arr[idx] = market.spread_for_rating(term.rating)
            guess_arr[idx] = (
                term.coupon_rate if term.coupon_rate > 0.0 else market.discount_curve.zero_rates[0]
            )
            bond_ids.append(term.bond_id)

        times_ytm = np.zeros((n, max_len), dtype=np.float64)
        times_curve = np.zeros((n, max_len), dtype=np.float64)
        cashflows = np.zeros((n, max_len), dtype=np.float64)
        valid_mask = np.zeros((n, max_len), dtype=bool)

        for idx, flows in enumerate(all_flows):
            k = len(flows)
            if k > 0:
                arr = np.asarray(flows, dtype=np.float64)
                times_ytm[idx, :k] = arr[:, 0]
                times_curve[idx, :k] = arr[:, 1]
                cashflows[idx, :k] = arr[:, 2]
                valid_mask[idx, :k] = True

        compile_ms = (time.perf_counter() - t0) * 1000.0
        return CompiledBondBatch(
            bond_ids=tuple(bond_ids),
            times_ytm=times_ytm,
            times_curve=times_curve,
            cashflows=cashflows,
            valid_mask=valid_mask,
            accrued=accrued_arr,
            freqs=freqs_arr,
            rating_spreads=spreads_arr,
            initial_guesses=guess_arr,
            compile_time_ms=compile_ms,
        )

    def price_compiled_batch(
        self,
        batch: CompiledBondBatch,
        market: MarketSnapshot,
        extra_spread_bps: float = 0.0,
        tol: float = 1e-11,
        max_iter: int = 80,
    ) -> BatchValuationOutput:
        """Price a compiled bond batch against a MarketSnapshot and solve YTM + risk."""
        t_price_start = time.perf_counter()

        # 1. Curve discounting across all cash flows in one vectorized lookup
        valid_t = batch.times_curve[batch.valid_mask]
        dfs_flat = market.discount_curve.discount_factors_array(valid_t)
        dfs = np.zeros_like(batch.times_curve)
        dfs[batch.valid_mask] = dfs_flat

        total_spread = (batch.rating_spreads + extra_spread_bps * 1e-4)[:, None]
        spread_dfs = np.where(batch.valid_mask, dfs * np.exp(-total_spread * batch.times_curve), 0.0)
        dirty_prices = np.sum(batch.cashflows * spread_dfs, axis=1)
        clean_prices = dirty_prices - batch.accrued
        t_price_ms = (time.perf_counter() - t_price_start) * 1000.0

        # 2. Vectorized safeguarded Newton-Raphson + bisection YTM solver
        t_ytm_start = time.perf_counter()
        n = len(batch.bond_ids)
        m = batch.freqs[:, None]  # shape (N, 1)
        lo = -batch.freqs + 0.005
        hi = np.full(n, 5.0, dtype=np.float64)
        y = np.clip(batch.initial_guesses, lo + 1e-4, hi - 1e-4)

        for _ in range(max_iter):
            base = 1.0 + y[:, None] / m  # (N, 1)
            inv_base = 1.0 / base
            pow_df = np.where(batch.valid_mask, np.power(base, -m * batch.times_ytm), 0.0)
            pvs = batch.cashflows * pow_df
            f_val = np.sum(pvs, axis=1) - dirty_prices
            df_val = -np.sum(batch.times_ytm * pvs, axis=1) * inv_base[:, 0]

            converged = np.abs(f_val) <= tol
            if np.all(converged):
                break

            lo = np.where((~converged) & (f_val > 0.0), y, lo)
            hi = np.where((~converged) & (f_val <= 0.0), y, hi)

            with np.errstate(divide="ignore", invalid="ignore"):
                cand = np.where(df_val != 0.0, y - f_val / df_val, 0.5 * (lo + hi))
            use_newton = np.isfinite(cand) & (cand > lo) & (cand < hi)
            next_y = np.where(use_newton, cand, 0.5 * (lo + hi))
            y = np.where(converged, y, next_y)

            if np.all(np.abs(hi - lo) <= tol):
                break

        # 3. Vectorized risk analytics at solved YTM
        base = 1.0 + y[:, None] / m
        pow_df = np.where(batch.valid_mask, np.power(base, -m * batch.times_ytm), 0.0)
        pvs = batch.cashflows * pow_df
        mac_dur = np.sum(batch.times_ytm * pvs, axis=1) / dirty_prices
        mod_dur = mac_dur / base[:, 0]
        dv01 = (dirty_prices * mod_dur) * 1e-4
        d2p = np.sum(batch.times_ytm * (batch.times_ytm + 1.0 / m) * pvs, axis=1)
        convexity = (d2p / (base[:, 0] ** 2)) / dirty_prices

        t_ytm_ms = (time.perf_counter() - t_ytm_start) * 1000.0
        total_reprice_ms = t_price_ms + t_ytm_ms
        throughput = n / max(total_reprice_ms / 1000.0, 1e-9)

        return BatchValuationOutput(
            bond_ids=batch.bond_ids,
            clean_prices=clean_prices,
            dirty_prices=dirty_prices,
            accrued_interest=batch.accrued,
            ytms=y,
            macaulay_durations=mac_dur,
            modified_durations=mod_dur,
            dv01s=dv01,
            convexities=convexity,
            compile_time_ms=batch.compile_time_ms,
            market_price_time_ms=t_price_ms,
            ytm_solve_time_ms=t_ytm_ms,
            total_reprice_time_ms=total_reprice_ms,
            throughput_bonds_per_sec=throughput,
        )

    def benchmark_latency_percentiles(
        self,
        batch: CompiledBondBatch,
        market: MarketSnapshot,
        repeats: int = 25,
    ) -> Dict[str, float]:
        """Measure per-run latency percentiles and amortized per-bond latency."""
        durations_ms: List[float] = []
        n = len(batch.bond_ids)
        for i in range(repeats):
            shifted = market if i == 0 else MarketSnapshot(
                valuation_date=market.valuation_date,
                discount_curve=market.discount_curve.parallel_shift((i - repeats // 2) * 0.5),
                credit_spreads_bps=market.credit_spreads_bps,
                forward_curve=market.forward_curve,
            )
            res = self.price_compiled_batch(batch, shifted)
            durations_ms.append(res.total_reprice_time_ms)

        arr = np.asarray(durations_ms, dtype=np.float64)
        p50_ms = float(np.percentile(arr, 50))
        p95_ms = float(np.percentile(arr, 95))
        p99_ms = float(np.percentile(arr, 99))
        return {
            "batch_size": float(n),
            "repeats": float(repeats),
            "p50_batch_ms": p50_ms,
            "p95_batch_ms": p95_ms,
            "p99_batch_ms": p99_ms,
            "p50_per_bond_us": (p50_ms * 1000.0) / n,
            "p99_per_bond_us": (p99_ms * 1000.0) / n,
            "throughput_bonds_per_sec": n / (p50_ms / 1000.0),
        }


def generate_synthetic_portfolio(
    count: int,
    seed: int,
    valuation_date: date,
) -> List[BondTermSheet]:
    """Generate a deterministic out-of-sample portfolio of heterogeneous bonds."""
    rng = np.random.default_rng(seed)
    day_counts = (
        DayCountConvention.ACT_ACT_ICMA,
        DayCountConvention.ACT_ACT_ISDA,
        DayCountConvention.ACT_365F,
        DayCountConvention.ACT_360,
        DayCountConvention.THIRTY_360_US,
        DayCountConvention.THIRTY_E_360,
    )
    freqs = (Frequency.ANNUAL, Frequency.SEMI_ANNUAL, Frequency.QUARTERLY)
    ratings = ("SOV", "AAA", "AA", "A", "BBB")
    bdcs = (
        BusinessDayConvention.MODIFIED_FOLLOWING,
        BusinessDayConvention.FOLLOWING,
        BusinessDayConvention.PRECEDING,
    )

    portfolio: List[BondTermSheet] = []
    for i in range(count):
        age_days = int(rng.integers(30, 900))
        tenor_days = int(rng.integers(365, 365 * 12))
        issue = valuation_date - timedelta(days=age_days)
        maturity = valuation_date + timedelta(days=tenor_days)
        dc = day_counts[int(rng.integers(0, len(day_counts)))]
        bdc = bdcs[int(rng.integers(0, len(bdcs)))]
        rating = ratings[int(rng.integers(0, len(ratings)))]

        kind_roll = float(rng.random())
        if kind_roll < 0.12:
            btype = BondType.ZERO_COUPON
            freq = Frequency.ZERO
            coupon = 0.0
            step_sched = ()
            amort_sched = ()
        elif kind_roll < 0.25:
            btype = BondType.STEP_UP
            freq = freqs[int(rng.integers(0, len(freqs)))]
            coupon = round(float(rng.uniform(0.045, 0.085)), 4)
            mid_dt = issue + timedelta(days=(maturity - issue).days // 2)
            step_sched = ((mid_dt, round(coupon + 0.015, 4)),)
            amort_sched = ()
        elif kind_roll < 0.38:
            btype = BondType.AMORTIZING
            freq = freqs[int(rng.integers(0, len(freqs)))]
            coupon = round(float(rng.uniform(0.055, 0.095)), 4)
            step_sched = ()
            d1 = valuation_date + timedelta(days=max(60, tenor_days // 3))
            d2 = valuation_date + timedelta(days=max(120, (2 * tenor_days) // 3))
            amort_sched = ((d1, 0.25), (d2, 0.25))
        elif kind_roll < 0.50:
            btype = BondType.FLOATING
            freq = Frequency.QUARTERLY
            coupon = round(float(rng.uniform(0.055, 0.08)), 4)
            step_sched = ()
            amort_sched = ()
        else:
            btype = BondType.FIXED
            freq = freqs[int(rng.integers(0, len(freqs)))]
            coupon = round(float(rng.uniform(0.04, 0.105)), 4)
            step_sched = ()
            amort_sched = ()

        portfolio.append(
            BondTermSheet(
                bond_id=f"YUBI-SYN-{seed}-{i:05d}",
                bond_type=btype,
                issue_date=issue,
                maturity_date=maturity,
                face_value=100.0,
                coupon_rate=coupon,
                frequency=freq,
                day_count=dc,
                business_day_convention=bdc,
                stub_type=StubType.AUTO_BACKWARD,
                rating=rating,
                floating_spread_bps=125.0 if btype == BondType.FLOATING else 0.0,
                floating_floor=0.03 if btype == BondType.FLOATING else None,
                step_up_schedule=step_sched,
                amortization_schedule=amort_sched,
            )
        )
    return portfolio

"""Deterministic market data curves, vectorized discount interpolation, and stress generators."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Dict, Iterable, Sequence, Tuple

import numpy as np

from .conventions import Compounding


@dataclass(frozen=True)
class YieldCurve:
    """Zero-rate term structure supporting arbitrage-free log-linear DF interpolation."""

    valuation_date: date
    tenors_years: Tuple[float, ...]
    zero_rates: Tuple[float, ...]
    compounding: Compounding = Compounding.CONTINUOUS
    interpolation: str = "LOG_LINEAR_DF"
    name: str = "GOVT_ZERO"

    def __post_init__(self) -> None:
        if len(self.tenors_years) == 0:
            raise ValueError("YieldCurve requires at least one tenor pillar.")
        if len(self.tenors_years) != len(self.zero_rates):
            raise ValueError("tenors_years and zero_rates must have equal length.")
        prev = -1.0
        for t, r in zip(self.tenors_years, self.zero_rates):
            if not math.isfinite(t) or not math.isfinite(r):
                raise ValueError("YieldCurve tenors and rates must be finite.")
            if t <= 0.0:
                raise ValueError("YieldCurve tenors must be strictly positive.")
            if t <= prev:
                raise ValueError("YieldCurve tenors must be strictly increasing.")
            if r <= -0.99:
                raise ValueError("Zero rate below -99% is economically invalid.")
            prev = t
        if self.interpolation not in {"LOG_LINEAR_DF", "LINEAR_ZERO"}:
            raise ValueError(f"Unsupported interpolation mode: {self.interpolation}")

    @classmethod
    def from_pillars(
        cls,
        valuation_date: date,
        pillars: Sequence[Tuple[float, float]],
        compounding: Compounding = Compounding.CONTINUOUS,
        interpolation: str = "LOG_LINEAR_DF",
        name: str = "GOVT_ZERO",
    ) -> "YieldCurve":
        sorted_pillars = sorted(pillars, key=lambda x: x[0])
        return cls(
            valuation_date=valuation_date,
            tenors_years=tuple(float(t) for t, _ in sorted_pillars),
            zero_rates=tuple(float(r) for _, r in sorted_pillars),
            compounding=compounding,
            interpolation=interpolation,
            name=name,
        )

    def _df_at_pillar(self, t: float, r: float) -> float:
        if self.compounding == Compounding.CONTINUOUS:
            return math.exp(-r * t)
        # Annualized periodic compounding (1 + r)^(-t)
        return (1.0 + r) ** (-t)

    def _pillar_log_dfs(self) -> np.ndarray:
        t_arr = np.asarray(self.tenors_years, dtype=np.float64)
        r_arr = np.asarray(self.zero_rates, dtype=np.float64)
        if self.compounding == Compounding.CONTINUOUS:
            return -r_arr * t_arr
        return -t_arr * np.log1p(r_arr)

    def discount_factor(self, t: float) -> float:
        """Compute discount factor DF(t) for maturity t in years."""
        if t < 0.0:
            raise ValueError(f"Discount maturity cannot be negative: {t}")
        if t == 0.0:
            return 1.0

        tenors = self.tenors_years
        rates = self.zero_rates
        n = len(tenors)

        if t <= tenors[0]:
            return self._df_at_pillar(t, rates[0])
        if t >= tenors[-1]:
            return self._df_at_pillar(t, rates[-1])

        # Binary search for bracketing interval [i, i+1]
        lo, hi = 0, n - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if tenors[mid] <= t:
                lo = mid
            else:
                hi = mid

        t0, t1 = tenors[lo], tenors[hi]
        r0, r1 = rates[lo], rates[hi]
        w = (t - t0) / (t1 - t0)

        if self.interpolation == "LOG_LINEAR_DF":
            ln_df0 = math.log(self._df_at_pillar(t0, r0))
            ln_df1 = math.log(self._df_at_pillar(t1, r1))
            return math.exp(ln_df0 + w * (ln_df1 - ln_df0))

        r_interp = r0 + w * (r1 - r0)
        return self._df_at_pillar(t, r_interp)

    def discount_factors_array(self, t_arr: np.ndarray) -> np.ndarray:
        """Vectorized discount factor evaluation over an array of tenors (years)."""
        t = np.asarray(t_arr, dtype=np.float64)
        if np.any(t < 0.0):
            raise ValueError("Discount maturities cannot be negative.")

        tenors = np.asarray(self.tenors_years, dtype=np.float64)
        rates = np.asarray(self.zero_rates, dtype=np.float64)

        if self.interpolation == "LOG_LINEAR_DF":
            log_dfs = self._pillar_log_dfs()
            # Inside range: linear interp of log(DF)
            interp_log_df = np.interp(t, tenors, log_dfs)
            # Outside boundaries: flat zero rate extrapolation
            left_mask = t < tenors[0]
            right_mask = t > tenors[-1]
            if self.compounding == Compounding.CONTINUOUS:
                if np.any(left_mask):
                    interp_log_df[left_mask] = -rates[0] * t[left_mask]
                if np.any(right_mask):
                    interp_log_df[right_mask] = -rates[-1] * t[right_mask]
            else:
                if np.any(left_mask):
                    interp_log_df[left_mask] = -t[left_mask] * math.log1p(rates[0])
                if np.any(right_mask):
                    interp_log_df[right_mask] = -t[right_mask] * math.log1p(rates[-1])
            out = np.exp(interp_log_df)
            out = np.where(t == 0.0, 1.0, out)
            return out

        interp_r = np.interp(t, tenors, rates)
        if self.compounding == Compounding.CONTINUOUS:
            out = np.exp(-interp_r * t)
        else:
            out = np.power(1.0 + interp_r, -t)
        return np.where(t == 0.0, 1.0, out)

    def zero_rate(self, t: float) -> float:
        """Return implied zero rate at maturity t in the curve's compounding convention."""
        if t <= 0.0:
            return self.zero_rates[0]
        df = self.discount_factor(t)
        if self.compounding == Compounding.CONTINUOUS:
            return -math.log(df) / t
        return df ** (-1.0 / t) - 1.0

    def forward_rate(self, t1: float, t2: float) -> float:
        """Return annualized forward rate between t1 and t2."""
        if t2 <= t1:
            raise ValueError("Forward period requires t2 > t1.")
        df1 = self.discount_factor(t1)
        df2 = self.discount_factor(t2)
        dt = t2 - t1
        if self.compounding == Compounding.CONTINUOUS:
            return math.log(df1 / df2) / dt
        return (df1 / df2) ** (1.0 / dt) - 1.0

    def parallel_shift(self, shift_bps: float) -> "YieldCurve":
        """Return a new YieldCurve shifted in parallel by shift_bps basis points."""
        delta = shift_bps * 1e-4
        return YieldCurve(
            valuation_date=self.valuation_date,
            tenors_years=self.tenors_years,
            zero_rates=tuple(r + delta for r in self.zero_rates),
            compounding=self.compounding,
            interpolation=self.interpolation,
            name=f"{self.name}_SHIFT_{shift_bps:+.2f}bp",
        )

    def key_rate_shift(
        self,
        key_tenor: float,
        shift_bps: float,
        left_tenor: float | None = None,
        right_tenor: float | None = None,
    ) -> "YieldCurve":
        """Apply a triangular tent bump (with flat outer wings) centered at key_tenor."""
        delta = shift_bps * 1e-4
        shifted = []
        for t, r in zip(self.tenors_years, self.zero_rates):
            if left_tenor is not None and t <= left_tenor:
                w = 0.0
            elif right_tenor is not None and t >= right_tenor:
                w = 0.0
            elif t <= key_tenor:
                w = 1.0 if left_tenor is None else (t - left_tenor) / max(key_tenor - left_tenor, 1e-9)
            else:
                w = 1.0 if right_tenor is None else (right_tenor - t) / max(right_tenor - key_tenor, 1e-9)
            shifted.append(r + w * delta)
        return YieldCurve(
            valuation_date=self.valuation_date,
            tenors_years=self.tenors_years,
            zero_rates=tuple(shifted),
            compounding=self.compounding,
            interpolation=self.interpolation,
            name=f"{self.name}_KR_{key_tenor}Y",
        )


@dataclass(frozen=True)
class MarketSnapshot:
    """Complete deterministic market snapshot for valuation."""

    valuation_date: date
    discount_curve: YieldCurve
    credit_spreads_bps: Dict[str, float] = field(default_factory=dict)
    forward_curve: YieldCurve | None = None

    def spread_for_rating(self, rating: str) -> float:
        """Return credit spread in decimal (e.g., 0.0125 for 125 bps)."""
        return self.credit_spreads_bps.get(rating.upper(), 0.0) * 1e-4

    def effective_discount_curve(self, rating: str) -> YieldCurve:
        """Shift base discount curve by the issuer credit spread."""
        spread_bps = self.credit_spreads_bps.get(rating.upper(), 0.0)
        if spread_bps == 0.0:
            return self.discount_curve
        return self.discount_curve.parallel_shift(spread_bps)


def generate_nelson_siegel_curve(
    valuation_date: date,
    beta0: float = 0.072,
    beta1: float = -0.014,
    beta2: float = 0.008,
    tau: float = 2.2,
    tenors: Iterable[float] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0),
) -> YieldCurve:
    """Generate a smooth parametric Nelson-Siegel yield curve without lookup tables."""
    pillars = []
    for t in tenors:
        x = t / tau
        factor1 = (1.0 - math.exp(-x)) / x
        factor2 = factor1 - math.exp(-x)
        rate = max(0.0005, beta0 + beta1 * factor1 + beta2 * factor2)
        pillars.append((t, rate))
    return YieldCurve.from_pillars(valuation_date=valuation_date, pillars=pillars)


def generate_synthetic_market(seed: int, valuation_date: date) -> MarketSnapshot:
    """Create a deterministic out-of-sample market snapshot from a PRNG seed."""
    rng = np.random.default_rng(seed)
    beta0 = float(rng.uniform(0.050, 0.095))
    beta1 = float(rng.uniform(-0.025, 0.015))
    beta2 = float(rng.uniform(-0.015, 0.025))
    tau = float(rng.uniform(1.2, 3.5))
    curve = generate_nelson_siegel_curve(
        valuation_date=valuation_date,
        beta0=beta0,
        beta1=beta1,
        beta2=beta2,
        tau=tau,
    )
    spreads = {
        "SOV": 0.0,
        "AAA": float(rng.uniform(35.0, 65.0)),
        "AA": float(rng.uniform(75.0, 120.0)),
        "A": float(rng.uniform(135.0, 210.0)),
        "BBB": float(rng.uniform(225.0, 360.0)),
        "BB": float(rng.uniform(420.0, 650.0)),
    }
    return MarketSnapshot(
        valuation_date=valuation_date,
        discount_curve=curve,
        credit_spreads_bps=spreads,
        forward_curve=curve.parallel_shift(float(rng.uniform(10.0, 35.0))),
    )

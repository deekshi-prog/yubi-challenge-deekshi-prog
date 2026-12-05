"""Bond price elasticity of demand, yield sensitivity, and auction clearing solver."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import List, Sequence, Tuple

from .conventions import DEFAULT_CALENDAR, HolidayCalendar
from .market_data import YieldCurve
from .pricing import AnalyticalPricingEngine, _compounding_frequency
from .schedule import build_schedule
from .term_sheet import BondTermSheet


@dataclass(frozen=True)
class DemandSegment:
    """Investor demand segment parameterized by price elasticity and yield semi-elasticity."""

    name: str
    base_demand: float
    reference_price: float
    price_elasticity_coeff: float = -1.25
    yield_sensitivity_beta: float = 18.0

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Segment name must be non-empty.")
        if self.base_demand <= 0.0 or not math.isfinite(self.base_demand):
            raise ValueError("base_demand must be finite and strictly positive.")
        if self.reference_price <= 0.0 or not math.isfinite(self.reference_price):
            raise ValueError("reference_price must be finite and strictly positive.")
        if self.price_elasticity_coeff > 0.0:
            raise ValueError("price_elasticity_coeff must be <= 0 to satisfy the law of demand.")
        if self.yield_sensitivity_beta < 0.0:
            raise ValueError("yield_sensitivity_beta must be >= 0.")
        if self.price_elasticity_coeff == 0.0 and self.yield_sensitivity_beta == 0.0:
            raise ValueError("At least one elasticity parameter must be non-zero.")


@dataclass(frozen=True)
class ElasticityQuote:
    """Point demand, analytical elasticities, and implied yield at a quoted clean price."""

    clean_price: float
    ytm: float
    total_demand: float
    price_elasticity: float
    yield_elasticity: float
    dp_dy: float


@dataclass(frozen=True)
class AuctionClearingResult:
    """Market-clearing solution for a target bond issuance supply."""

    target_supply: float
    clearing_clean_price: float
    clearing_ytm: float
    clearing_demand: float
    price_elasticity_at_clear: float
    bid_to_cover_at_ref: float
    issuance_proceeds: float


class DemandElasticityModel:
    """Microeconomic demand model coupled directly to deterministic bond cash-flow math."""

    def __init__(
        self,
        term: BondTermSheet,
        settlement_date: date,
        segments: Sequence[DemandSegment],
        calendar: HolidayCalendar = DEFAULT_CALENDAR,
        forward_curve: YieldCurve | None = None,
    ) -> None:
        if not segments:
            raise ValueError("DemandElasticityModel requires at least one DemandSegment.")
        self.term = term
        self.settlement_date = settlement_date
        self.segments = tuple(segments)
        self.engine = AnalyticalPricingEngine(calendar=calendar)
        self.schedule = build_schedule(
            term=term,
            settlement_date=settlement_date,
            calendar=calendar,
            forward_curve=forward_curve,
            valuation_date=settlement_date,
        )
        self.flows = self.engine._extract_float_flows(self.schedule)
        self.accrued = float(self.schedule.accrued_interest)
        self.m = _compounding_frequency(term)

        # Cache reference YTM for each segment's reference price
        self._ref_ytms: List[float] = []
        for seg in self.segments:
            ref_dirty = seg.reference_price + self.accrued
            ref_y = self.engine.solve_ytm_from_flows(
                self.flows,
                ref_dirty,
                self.m,
                initial_guess=term.coupon_rate if term.coupon_rate > 0 else 0.06,
            )
            self._ref_ytms.append(ref_y)

    def _dp_dy(self, ytm: float) -> float:
        base = 1.0 + ytm / self.m
        if base <= 0.0:
            raise ValueError("Yield violates 1 + y/m > 0.")
        inv_base = 1.0 / base
        deriv = 0.0
        for t, _, cf in self.flows:
            pv = cf * (base ** (-self.m * t))
            deriv -= t * pv * inv_base
        return deriv

    def evaluate(self, clean_price: float) -> ElasticityQuote:
        """Evaluate aggregate demand and exact analytical price/yield elasticities at clean_price."""
        if clean_price <= 0.0:
            raise ValueError("clean_price must be strictly positive.")
        dirty = clean_price + self.accrued
        ytm = self.engine.solve_ytm_from_flows(
            self.flows,
            dirty,
            self.m,
            initial_guess=self.term.coupon_rate if self.term.coupon_rate > 0 else 0.06,
        )
        dp_dy = self._dp_dy(ytm)

        seg_demands: List[float] = []
        seg_ep: List[float] = []
        seg_ey: List[float] = []

        for seg, ref_y in zip(self.segments, self._ref_ytms):
            price_ratio = clean_price / seg.reference_price
            # Clamp exponent argument for numerical safety against extreme far-out guesses
            exp_arg = max(-50.0, min(50.0, seg.yield_sensitivity_beta * (ytm - ref_y)))
            q_k = seg.base_demand * (price_ratio ** seg.price_elasticity_coeff) * math.exp(exp_arg)

            ep_k = seg.price_elasticity_coeff + seg.yield_sensitivity_beta * (clean_price / dp_dy)
            ey_k = seg.price_elasticity_coeff * (ytm / clean_price) * dp_dy + seg.yield_sensitivity_beta * ytm

            seg_demands.append(q_k)
            seg_ep.append(ep_k)
            seg_ey.append(ey_k)

        total_q = sum(seg_demands)
        agg_ep = sum(q * ep for q, ep in zip(seg_demands, seg_ep)) / total_q
        agg_ey = sum(q * ey for q, ey in zip(seg_demands, seg_ey)) / total_q

        return ElasticityQuote(
            clean_price=clean_price,
            ytm=ytm,
            total_demand=total_q,
            price_elasticity=agg_ep,
            yield_elasticity=agg_ey,
            dp_dy=dp_dy,
        )

    def arc_elasticity(self, price_1: float, price_2: float) -> float:
        """Compute midpoint arc price elasticity between two clean prices."""
        if price_1 == price_2:
            return self.evaluate(price_1).price_elasticity
        q1 = self.evaluate(price_1).total_demand
        q2 = self.evaluate(price_2).total_demand
        dq_rel = (q2 - q1) / (0.5 * (q1 + q2))
        dp_rel = (price_2 - price_1) / (0.5 * (price_1 + price_2))
        return dq_rel / dp_rel

    def solve_clearing_price(
        self,
        target_supply: float,
        min_price: float = 20.0,
        max_price: float = 200.0,
        tol: float = 1e-8,
        max_iter: int = 100,
    ) -> AuctionClearingResult:
        """Solve unique market-clearing clean price where Q(P*) == target_supply."""
        if target_supply <= 0.0:
            raise ValueError("target_supply must be strictly positive.")

        lo = max(min_price, max(0.5, -self.accrued + 0.5))
        hi = max_price

        q_lo = self.evaluate(lo).total_demand
        q_hi = self.evaluate(hi).total_demand
        while q_lo < target_supply and lo > max(0.5, -self.accrued + 0.25):
            lo *= 0.7
            q_lo = self.evaluate(lo).total_demand
        while q_hi > target_supply and hi < 500.0:
            hi *= 1.5
            q_hi = self.evaluate(hi).total_demand

        if q_lo < target_supply or q_hi > target_supply:
            raise ValueError(
                f"Target supply {target_supply} outside clearing demand bounds [{q_hi:.2f}, {q_lo:.2f}]."
            )

        # Q(P) is strictly decreasing in P, so bisection is unconditionally convergent.
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            quote = self.evaluate(mid)
            err = quote.total_demand - target_supply
            if abs(err) <= tol or abs(hi - lo) <= tol:
                ref_price = self.segments[0].reference_price
                ref_demand = self.evaluate(ref_price).total_demand
                return AuctionClearingResult(
                    target_supply=target_supply,
                    clearing_clean_price=mid,
                    clearing_ytm=quote.ytm,
                    clearing_demand=quote.total_demand,
                    price_elasticity_at_clear=quote.price_elasticity,
                    bid_to_cover_at_ref=ref_demand / target_supply,
                    issuance_proceeds=(mid / 100.0) * target_supply,
                )
            if err > 0.0:
                lo = mid
            else:
                hi = mid

        mid = 0.5 * (lo + hi)
        quote = self.evaluate(mid)
        ref_demand = self.evaluate(self.segments[0].reference_price).total_demand
        return AuctionClearingResult(
            target_supply=target_supply,
            clearing_clean_price=mid,
            clearing_ytm=quote.ytm,
            clearing_demand=quote.total_demand,
            price_elasticity_at_clear=quote.price_elasticity,
            bid_to_cover_at_ref=ref_demand / target_supply,
            issuance_proceeds=(mid / 100.0) * target_supply,
        )

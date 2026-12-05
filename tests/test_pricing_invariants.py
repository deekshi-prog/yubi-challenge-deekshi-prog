"""Invariant verification suite for bond pricing, YTM/Z-spread solvers, and risk metrics."""

from __future__ import annotations

import sys
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yubi_bond_engine.batch_engine import VectorizedBatchEngine, generate_synthetic_portfolio
from yubi_bond_engine.conventions import (
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
)
from yubi_bond_engine.market_data import generate_synthetic_market
from yubi_bond_engine.pricing import AnalyticalPricingEngine, DecimalPricingEngine
from yubi_bond_engine.schedule import build_schedule
from yubi_bond_engine.term_sheet import BondTermSheet


class TestPricingInvariants(unittest.TestCase):
    def setUp(self) -> None:
        self.val_date = date(2026, 12, 5)
        self.engine = AnalyticalPricingEngine()
        self.batch_engine = VectorizedBatchEngine()
        self.market = generate_synthetic_market(seed=42, valuation_date=self.val_date)

    def test_par_bond_yield_equals_coupon_on_coupon_date(self) -> None:
        term = BondTermSheet(
            bond_id="PAR-CHECK",
            bond_type=BondType.FIXED,
            issue_date=date(2025, 6, 15),
            maturity_date=date(2035, 6, 15),
            face_value=100.0,
            coupon_rate=0.075,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )
        res = self.engine.price_from_yield(term, settlement_date=date(2026, 6, 15), ytm=0.075)
        self.assertAlmostEqual(res.accrued_interest, 0.0, places=12)
        self.assertAlmostEqual(res.clean_price, 100.0, places=10)
        self.assertAlmostEqual(res.dirty_price, 100.0, places=10)

    def test_round_trip_ytm_and_decimal_parity_across_random_bonds(self) -> None:
        portfolio = generate_synthetic_portfolio(count=40, seed=99, valuation_date=self.val_date)
        for term in portfolio:
            market_res = self.engine.price_from_market(term, self.market)
            # Invariant 1: Clean + Accrued == Dirty
            self.assertAlmostEqual(
                market_res.clean_price + market_res.accrued_interest,
                market_res.dirty_price,
                places=11,
            )
            # Invariant 2: Price -> YTM -> Price round-trip parity
            re_priced = self.engine.price_from_yield(
                term,
                settlement_date=self.val_date,
                ytm=market_res.ytm,
                forward_curve=self.market.forward_curve,
            )
            self.assertAlmostEqual(re_priced.clean_price, market_res.clean_price, places=8)

            # Invariant 3: 50-digit Decimal parity vs float64
            sched = build_schedule(
                term,
                self.val_date,
                forward_curve=self.market.forward_curve,
                valuation_date=self.val_date,
            )
            dec_clean, dec_dirty, _ = DecimalPricingEngine.price_from_yield_decimal(
                sched, Decimal(f"{market_res.ytm:.15f}")
            )
            self.assertLess(abs(float(dec_clean) - market_res.clean_price), 1e-8)
            self.assertLess(abs(float(dec_dirty) - market_res.dirty_price), 1e-8)

            # Invariant 4: Monotonicity & Positive Convexity
            self.assertGreater(market_res.modified_duration, 0.0)
            self.assertGreater(market_res.convexity, 0.0)
            up_res = self.engine.price_from_yield(
                term, self.val_date, market_res.ytm + 0.005, self.market.forward_curve
            )
            dn_res = self.engine.price_from_yield(
                term, self.val_date, market_res.ytm - 0.005, self.market.forward_curve
            )
            self.assertLess(up_res.dirty_price, market_res.dirty_price)
            self.assertGreater(dn_res.dirty_price, market_res.dirty_price)

    def test_z_spread_round_trip_and_dv01_finite_diff_parity(self) -> None:
        term = BondTermSheet(
            bond_id="ZSPREAD-DV01",
            bond_type=BondType.FIXED,
            issue_date=date(2024, 3, 15),
            maturity_date=date(2032, 3, 15),
            face_value=100.0,
            coupon_rate=0.0725,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        res = self.engine.price_from_market(term, self.market, extra_spread_bps=35.0)
        inverted = self.engine.analytics_from_clean_price(
            term, self.val_date, res.clean_price, market=self.market
        )
        expected_z = self.market.spread_for_rating(term.rating) * 1e4 + 35.0
        self.assertIsNotNone(inverted.z_spread_bps)
        self.assertAlmostEqual(inverted.z_spread_bps, expected_z, places=6)

        # Central finite-difference check on DV01 (+0.5bp / -0.5bp)
        p_dn = self.engine.price_from_yield(term, self.val_date, res.ytm - 0.00005).dirty_price
        p_up = self.engine.price_from_yield(term, self.val_date, res.ytm + 0.00005).dirty_price
        fd_dv01 = p_dn - p_up
        self.assertAlmostEqual(res.dv01, fd_dv01, places=6)

    def test_vectorized_batch_matches_scalar_engine(self) -> None:
        portfolio = generate_synthetic_portfolio(count=150, seed=777, valuation_date=self.val_date)
        compiled = self.batch_engine.compile_batch(portfolio, self.market)
        batch_out = self.batch_engine.price_compiled_batch(compiled, self.market)

        for idx, term in enumerate(portfolio):
            scalar = self.engine.price_from_market(term, self.market)
            self.assertAlmostEqual(float(batch_out.clean_prices[idx]), scalar.clean_price, places=8)
            self.assertAlmostEqual(float(batch_out.dirty_prices[idx]), scalar.dirty_price, places=8)
            self.assertAlmostEqual(float(batch_out.ytms[idx]), scalar.ytm, places=8)
            self.assertAlmostEqual(float(batch_out.dv01s[idx]), scalar.dv01, places=8)
            self.assertAlmostEqual(float(batch_out.convexities[idx]), scalar.convexity, places=7)

    def test_key_rate_partition_of_unity_invariant(self) -> None:
        key_tenors = [0.5, 2.0, 5.0, 10.0, 30.0]
        sum_shifted = [0.0] * len(self.market.discount_curve.zero_rates)
        base_rates = self.market.discount_curve.zero_rates
        bump_bps = 10.0
        for idx, kt in enumerate(key_tenors):
            left = None if idx == 0 else key_tenors[idx - 1]
            right = None if idx == len(key_tenors) - 1 else key_tenors[idx + 1]
            kr_curve = self.market.discount_curve.key_rate_shift(kt, bump_bps, left, right)
            for j, (r_kr, r_base) in enumerate(zip(kr_curve.zero_rates, base_rates)):
                sum_shifted[j] += r_kr - r_base
        for delta in sum_shifted:
            self.assertAlmostEqual(delta, bump_bps * 1e-4, places=12)


if __name__ == "__main__":
    unittest.main()

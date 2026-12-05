"""Price elasticity of demand invariants, auction clearing, and stress workload tests."""

from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yubi_bond_engine.batch_engine import VectorizedBatchEngine, generate_synthetic_portfolio
from yubi_bond_engine.conventions import BondType, DayCountConvention, Frequency
from yubi_bond_engine.elasticity import DemandElasticityModel, DemandSegment
from yubi_bond_engine.market_data import generate_synthetic_market
from yubi_bond_engine.pricing import AnalyticalPricingEngine
from yubi_bond_engine.term_sheet import BondTermSheet


class TestElasticityAndStress(unittest.TestCase):
    def setUp(self) -> None:
        self.val_date = date(2026, 12, 5)
        self.term = BondTermSheet(
            bond_id="ELAST-BOND",
            bond_type=BondType.FIXED,
            issue_date=date(2025, 1, 15),
            maturity_date=date(2032, 1, 15),
            face_value=100.0,
            coupon_rate=0.075,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        segments = [
            DemandSegment("Inst_A", base_demand=500.0, reference_price=100.0,
                          price_elasticity_coeff=-0.9, yield_sensitivity_beta=15.0),
            DemandSegment("Wealth_B", base_demand=300.0, reference_price=100.0,
                          price_elasticity_coeff=-1.6, yield_sensitivity_beta=25.0),
        ]
        self.model = DemandElasticityModel(self.term, self.val_date, segments)

    def test_law_of_demand_and_analytic_elasticity_parity(self) -> None:
        eps = 1e-4
        for p in (92.0, 96.5, 100.0, 104.2, 110.0):
            q = self.model.evaluate(p)
            self.assertGreater(q.total_demand, 0.0)
            self.assertLess(q.price_elasticity, 0.0)
            self.assertGreater(q.yield_elasticity, 0.0)

            # Verify analytic point elasticity against central finite difference
            q_plus = self.model.evaluate(p + eps).total_demand
            q_minus = self.model.evaluate(p - eps).total_demand
            dq_dp_fd = (q_plus - q_minus) / (2.0 * eps)
            ep_fd = (p / q.total_demand) * dq_dp_fd
            self.assertAlmostEqual(q.price_elasticity, ep_fd, places=5)

    def test_auction_clearing_monotonicity(self) -> None:
        c_small = self.model.solve_clearing_price(600.0)
        c_mid = self.model.solve_clearing_price(800.0)
        c_large = self.model.solve_clearing_price(1100.0)

        self.assertAlmostEqual(c_small.clearing_demand, 600.0, places=5)
        self.assertAlmostEqual(c_mid.clearing_demand, 800.0, places=5)
        self.assertAlmostEqual(c_large.clearing_demand, 1100.0, places=5)

        # Higher issuance size requires lower clearing price (higher clearing yield)
        self.assertGreater(c_small.clearing_clean_price, c_mid.clearing_clean_price)
        self.assertGreater(c_mid.clearing_clean_price, c_large.clearing_clean_price)
        self.assertLess(c_small.clearing_ytm, c_large.clearing_ytm)

    def test_extreme_yield_regimes_converge(self) -> None:
        engine = AnalyticalPricingEngine()
        for extreme_y in (-0.02, 0.0, 0.0001, 0.25, 0.40):
            res = engine.price_from_yield(self.term, self.val_date, extreme_y)
            inverted = engine.analytics_from_clean_price(self.term, self.val_date, res.clean_price)
            self.assertAlmostEqual(inverted.ytm, extreme_y, places=9)

    def test_1000_bond_out_of_sample_stress_invariants(self) -> None:
        market = generate_synthetic_market(seed=31415, valuation_date=self.val_date)
        portfolio = generate_synthetic_portfolio(count=1000, seed=31415, valuation_date=self.val_date)
        batch_engine = VectorizedBatchEngine()
        compiled = batch_engine.compile_batch(portfolio, market)
        out = batch_engine.price_compiled_batch(compiled, market)

        self.assertTrue(np.all(np.isfinite(out.dirty_prices)))
        self.assertTrue(np.all(out.dirty_prices > 0.0))
        self.assertTrue(np.all(out.modified_durations > 0.0))
        self.assertTrue(np.all(out.convexities > 0.0))


if __name__ == "__main__":
    unittest.main()

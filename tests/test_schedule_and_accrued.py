"""Schedule generation, stub handling, calendar rolling, and accrued interest tests."""

from __future__ import annotations

import sys
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yubi_bond_engine.conventions import (
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    HolidayCalendar,
    StubType,
)
from yubi_bond_engine.schedule import build_schedule
from yubi_bond_engine.term_sheet import BondTermSheet


class TestScheduleAndAccrued(unittest.TestCase):
    def test_modified_following_month_end_rollback(self) -> None:
        # Oct 31, 2026 is Saturday; Following is Nov 2 (next month), so Modified Following rolls back to Oct 30.
        cal = HolidayCalendar.from_dates("TEST", [])
        adjusted = cal.adjust(date(2026, 10, 31), BusinessDayConvention.MODIFIED_FOLLOWING)
        self.assertEqual(adjusted, date(2026, 10, 30))

        # Holiday on Friday Oct 30 rolls further back to Thursday Oct 29
        cal_hol = HolidayCalendar.from_dates("TEST_HOL", [date(2026, 10, 30)])
        self.assertEqual(
            cal_hol.adjust(date(2026, 10, 31), BusinessDayConvention.MODIFIED_FOLLOWING),
            date(2026, 10, 29),
        )

    def test_short_first_vs_long_first_stub(self) -> None:
        base_kwargs = dict(
            bond_id="STUB-TEST",
            bond_type=BondType.FIXED,
            issue_date=date(2026, 4, 10),
            maturity_date=date(2027, 12, 15),
            coupon_rate=0.08,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )
        short_sched = build_schedule(
            BondTermSheet(**base_kwargs, stub_type=StubType.SHORT_FIRST),
            settlement_date=date(2026, 5, 1),
        )
        long_sched = build_schedule(
            BondTermSheet(**base_kwargs, stub_type=StubType.LONG_FIRST),
            settlement_date=date(2026, 5, 1),
        )
        # Short first: Apr 10->Jun 15, Jun 15->Dec 15, Dec 15->Jun 15, Jun 15->Dec 15 (4 periods)
        self.assertEqual(len(short_sched.periods), 4)
        self.assertEqual(short_sched.periods[0].accrual_end, date(2026, 6, 15))

        # Long first merges first two periods: Apr 10->Dec 15, Dec 15->Jun 15, Jun 15->Dec 15 (3 periods)
        self.assertEqual(len(long_sched.periods), 3)
        self.assertEqual(long_sched.periods[0].accrual_end, date(2026, 12, 15))

    def test_amortizing_principal_conservation_invariant(self) -> None:
        term = BondTermSheet(
            bond_id="AMORT-INV",
            bond_type=BondType.AMORTIZING,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2028, 1, 1),
            face_value=1000.0,
            coupon_rate=0.08,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            amortization_schedule=(
                (date(2027, 1, 1), 0.30),
                (date(2027, 7, 1), 0.30),
            ),
            redemption_price=102.0,
        )
        sched = build_schedule(term, settlement_date=date(2026, 6, 1))
        total_redemption = sum(p.principal_redemption for p in sched.periods)
        self.assertEqual(total_redemption, Decimal("1020"))
        # Coupons must strictly reflect declining outstanding principal
        self.assertEqual(sched.periods[0].outstanding_principal, Decimal("1000"))
        self.assertEqual(sched.periods[2].outstanding_principal, Decimal("700"))
        self.assertEqual(sched.periods[3].outstanding_principal, Decimal("400"))

    def test_step_up_coupon_schedule(self) -> None:
        term = BondTermSheet(
            bond_id="STEP-UP",
            bond_type=BondType.STEP_UP,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2028, 1, 1),
            face_value=100.0,
            coupon_rate=0.06,
            frequency=Frequency.ANNUAL,
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            step_up_schedule=((date(2027, 1, 1), 0.08),),
        )
        sched = build_schedule(term, settlement_date=date(2026, 1, 1))
        self.assertEqual(sched.periods[0].coupon_amount, Decimal("6"))
        self.assertEqual(sched.periods[1].coupon_amount, Decimal("8"))

    def test_ex_dividend_negative_accrued_and_coupon_exclusion(self) -> None:
        term = BondTermSheet(
            bond_id="EX-DIV",
            bond_type=BondType.FIXED,
            issue_date=date(2026, 1, 1),
            maturity_date=date(2027, 1, 1),
            face_value=100.0,
            coupon_rate=0.10,
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            ex_dividend_days=10,
        )
        # Next payment is 2026-07-01; settling 2026-06-25 is within 10-day ex-dividend window
        sched_ex = build_schedule(term, settlement_date=date(2026, 6, 25))
        self.assertTrue(sched_ex.is_ex_dividend)
        self.assertLess(sched_ex.accrued_interest, Decimal(0))
        # First future period (2026-07-01) is forfeited; only 2027-01-01 remains
        self.assertEqual(len(sched_ex.future_periods()), 1)
        self.assertEqual(sched_ex.future_periods()[0].payment_date, date(2027, 1, 1))

        # Settling 2026-06-15 is cum-dividend
        sched_cum = build_schedule(term, settlement_date=date(2026, 6, 15))
        self.assertFalse(sched_cum.is_ex_dividend)
        self.assertGreater(sched_cum.accrued_interest, Decimal(0))
        self.assertEqual(len(sched_cum.future_periods()), 2)


if __name__ == "__main__":
    unittest.main()

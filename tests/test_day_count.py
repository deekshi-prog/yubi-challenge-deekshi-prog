"""Unit and edge-case tests for institutional day-count conventions."""

from __future__ import annotations

import sys
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yubi_bond_engine.conventions import DayCountConvention, Frequency
from yubi_bond_engine.day_count import year_fraction, year_fraction_decimal


class TestDayCountConventions(unittest.TestCase):
    def test_zero_length_interval_is_zero(self) -> None:
        d = date(2026, 6, 15)
        for conv in DayCountConvention:
            self.assertEqual(year_fraction_decimal(d, d, conv), Decimal(0))

    def test_antisymmetry_invariant(self) -> None:
        d1 = date(2024, 2, 29)
        d2 = date(2026, 8, 31)
        for conv in (
            DayCountConvention.ACT_360,
            DayCountConvention.ACT_365F,
            DayCountConvention.ACT_ACT_ISDA,
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
        ):
            self.assertAlmostEqual(
                year_fraction(d1, d2, conv),
                -year_fraction(d2, d1, conv),
                places=12,
            )

    def test_act_360_and_act_365f(self) -> None:
        d1 = date(2026, 1, 1)
        d2 = date(2026, 7, 1)  # 181 days in non-leap year
        self.assertAlmostEqual(year_fraction(d1, d2, DayCountConvention.ACT_360), 181.0 / 360.0, places=12)
        self.assertAlmostEqual(year_fraction(d1, d2, DayCountConvention.ACT_365F), 181.0 / 365.0, places=12)

    def test_act_act_isda_leap_split(self) -> None:
        # 2024 is leap (366 days), 2025 is non-leap (365 days)
        d1 = date(2024, 7, 1)
        d2 = date(2025, 7, 1)
        expected = 184.0 / 366.0 + 181.0 / 365.0
        self.assertAlmostEqual(
            year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA), expected, places=12
        )
        # Full calendar leap year must equal exactly 1.0
        self.assertEqual(
            year_fraction_decimal(date(2024, 1, 1), date(2025, 1, 1), DayCountConvention.ACT_ACT_ISDA),
            Decimal(1),
        )

    def test_act_act_icma_regular_and_stub(self) -> None:
        ref_s = date(2026, 1, 15)
        ref_e = date(2026, 7, 15)  # 181 days
        mid = date(2026, 4, 15)    # 90 days
        # Full period semi-annual == 0.5 exactly
        self.assertEqual(
            year_fraction_decimal(
                ref_s, ref_e, DayCountConvention.ACT_ACT_ICMA, ref_s, ref_e, Frequency.SEMI_ANNUAL
            ),
            Decimal("0.5"),
        )
        expected_acc = 90.0 / (2.0 * 181.0)
        self.assertAlmostEqual(
            year_fraction(ref_s, mid, DayCountConvention.ACT_ACT_ICMA, ref_s, ref_e, Frequency.SEMI_ANNUAL),
            expected_acc,
            places=12,
        )

    def test_thirty_360_us_feb_eom_and_31st_rules(self) -> None:
        # Feb 28 (non-leap EOM) to Mar 31 -> D1 becomes 30, D2 becomes 30 => 30 days
        self.assertAlmostEqual(
            year_fraction(date(2025, 2, 28), date(2025, 3, 31), DayCountConvention.THIRTY_360_US),
            30.0 / 360.0,
            places=12,
        )
        # Leap Feb 29 to Mar 31 -> D1 becomes 30, D2 becomes 30 => 30 days
        self.assertAlmostEqual(
            year_fraction(date(2024, 2, 29), date(2024, 3, 31), DayCountConvention.THIRTY_360_US),
            30.0 / 360.0,
            places=12,
        )
        # Apr 30 to May 31 -> D1=30, so D2=30 => 30 days
        self.assertAlmostEqual(
            year_fraction(date(2026, 4, 30), date(2026, 5, 31), DayCountConvention.THIRTY_360_US),
            30.0 / 360.0,
            places=12,
        )

    def test_thirty_e_360(self) -> None:
        # Jan 31 to Feb 28 -> 30E/360 does NOT adjust Feb 28 to 30: (30 - 30) + (28 - 30) + 30 = 28
        self.assertAlmostEqual(
            year_fraction(date(2025, 1, 31), date(2025, 2, 28), DayCountConvention.THIRTY_E_360),
            28.0 / 360.0,
            places=12,
        )


if __name__ == "__main__":
    unittest.main()

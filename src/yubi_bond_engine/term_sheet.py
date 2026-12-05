"""Validated fixed-income term-sheet data model."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, Mapping, Optional, Tuple

from .conventions import (
    BondType,
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    StubType,
)


@dataclass(frozen=True)
class BondTermSheet:
    """Immutable, strictly validated term sheet for a fixed-income security."""

    bond_id: str
    bond_type: BondType
    issue_date: date
    maturity_date: date
    face_value: float = 100.0
    coupon_rate: float = 0.0
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCountConvention = DayCountConvention.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    stub_type: StubType = StubType.AUTO_BACKWARD
    dated_date: Optional[date] = None
    first_coupon_date: Optional[date] = None
    penultimate_coupon_date: Optional[date] = None
    end_of_month: bool = True
    ex_dividend_days: int = 0
    rating: str = "AAA"
    floating_spread_bps: float = 0.0
    floating_floor: Optional[float] = None
    floating_cap: Optional[float] = None
    step_up_schedule: Tuple[Tuple[date, float], ...] = field(default_factory=tuple)
    amortization_schedule: Tuple[Tuple[date, float], ...] = field(default_factory=tuple)
    redemption_price: float = 100.0

    def __post_init__(self) -> None:
        effective_dated = self.dated_date or self.issue_date
        if not self.bond_id.strip():
            raise ValueError("bond_id must be non-empty.")
        if not math.isfinite(self.face_value) or self.face_value <= 0.0:
            raise ValueError(f"face_value must be strictly positive, got {self.face_value}.")
        if not math.isfinite(self.coupon_rate) or self.coupon_rate < 0.0:
            raise ValueError(f"coupon_rate must be non-negative, got {self.coupon_rate}.")
        if not math.isfinite(self.redemption_price) or self.redemption_price <= 0.0:
            raise ValueError("redemption_price must be strictly positive.")
        if self.ex_dividend_days < 0:
            raise ValueError("ex_dividend_days cannot be negative.")
        if self.maturity_date <= effective_dated:
            raise ValueError("maturity_date must be strictly after dated_date/issue_date.")
        if effective_dated < self.issue_date:
            raise ValueError("dated_date cannot precede issue_date.")

        if self.first_coupon_date is not None:
            if not (effective_dated < self.first_coupon_date <= self.maturity_date):
                raise ValueError("first_coupon_date must lie in (dated_date, maturity_date].")
        if self.penultimate_coupon_date is not None:
            if not (effective_dated < self.penultimate_coupon_date < self.maturity_date):
                raise ValueError("penultimate_coupon_date must lie in (dated_date, maturity_date).")
        if self.first_coupon_date and self.penultimate_coupon_date:
            if self.first_coupon_date > self.penultimate_coupon_date:
                raise ValueError("first_coupon_date cannot be after penultimate_coupon_date.")

        if self.bond_type == BondType.ZERO_COUPON:
            if self.coupon_rate != 0.0:
                raise ValueError("ZERO_COUPON bond must have coupon_rate == 0.0.")
            if self.frequency != Frequency.ZERO:
                raise ValueError("ZERO_COUPON bond must have frequency == Frequency.ZERO.")
        else:
            if self.frequency == Frequency.ZERO:
                raise ValueError("Coupon-bearing bond cannot have Frequency.ZERO.")

        if self.floating_floor is not None and self.floating_cap is not None:
            if self.floating_floor > self.floating_cap:
                raise ValueError("floating_floor cannot exceed floating_cap.")

        if self.step_up_schedule:
            prev_dt = date.min
            for eff_dt, rate in self.step_up_schedule:
                if eff_dt <= prev_dt:
                    raise ValueError("step_up_schedule dates must be strictly increasing.")
                if not math.isfinite(rate) or rate < 0.0:
                    raise ValueError("step_up_schedule rates must be finite and non-negative.")
                prev_dt = eff_dt

        if self.amortization_schedule:
            prev_dt = date.min
            total_frac = 0.0
            for pay_dt, frac in self.amortization_schedule:
                if pay_dt <= prev_dt:
                    raise ValueError("amortization_schedule dates must be strictly increasing.")
                if not (effective_dated < pay_dt <= self.maturity_date):
                    raise ValueError("amortization dates must fall in (dated_date, maturity_date].")
                if not math.isfinite(frac) or frac <= 0.0 or frac > 1.0:
                    raise ValueError("amortization fraction must be in (0, 1].")
                total_frac += frac
                prev_dt = pay_dt
            if total_frac > 1.0 + 1e-9:
                raise ValueError(f"Total amortization fraction exceeds 1.0: {total_frac}")

    @property
    def effective_dated_date(self) -> date:
        return self.dated_date or self.issue_date

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "BondTermSheet":
        """Construct a validated BondTermSheet from a JSON-compatible dictionary."""
        parse_date = lambda v: date.fromisoformat(v) if isinstance(v, str) else v

        step_sched = tuple(
            (parse_date(item["effective_date"]), float(item["rate"]))
            for item in raw.get("step_up_schedule", ())
        )
        amort_sched = tuple(
            (parse_date(item["payment_date"]), float(item["fraction"]))
            for item in raw.get("amortization_schedule", ())
        )

        freq_val = raw.get("frequency", "SEMI_ANNUAL")
        if isinstance(freq_val, int):
            freq = Frequency(freq_val)
        else:
            freq = Frequency[str(freq_val).upper()]

        return cls(
            bond_id=str(raw["bond_id"]),
            bond_type=BondType(str(raw["bond_type"]).upper()),
            issue_date=parse_date(raw["issue_date"]),
            maturity_date=parse_date(raw["maturity_date"]),
            face_value=float(raw.get("face_value", 100.0)),
            coupon_rate=float(raw.get("coupon_rate", 0.0)),
            frequency=freq,
            day_count=DayCountConvention(str(raw.get("day_count", "ACT/ACT_ICMA"))),
            business_day_convention=BusinessDayConvention(
                str(raw.get("business_day_convention", "MODIFIED_FOLLOWING")).upper()
            ),
            stub_type=StubType(str(raw.get("stub_type", "AUTO_BACKWARD")).upper()),
            dated_date=parse_date(raw["dated_date"]) if raw.get("dated_date") else None,
            first_coupon_date=(
                parse_date(raw["first_coupon_date"]) if raw.get("first_coupon_date") else None
            ),
            penultimate_coupon_date=(
                parse_date(raw["penultimate_coupon_date"])
                if raw.get("penultimate_coupon_date")
                else None
            ),
            end_of_month=bool(raw.get("end_of_month", True)),
            ex_dividend_days=int(raw.get("ex_dividend_days", 0)),
            rating=str(raw.get("rating", "AAA")).upper(),
            floating_spread_bps=float(raw.get("floating_spread_bps", 0.0)),
            floating_floor=(
                float(raw["floating_floor"]) if raw.get("floating_floor") is not None else None
            ),
            floating_cap=(
                float(raw["floating_cap"]) if raw.get("floating_cap") is not None else None
            ),
            step_up_schedule=step_sched,
            amortization_schedule=amort_sched,
            redemption_price=float(raw.get("redemption_price", 100.0)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bond_id": self.bond_id,
            "bond_type": self.bond_type.value,
            "issue_date": self.issue_date.isoformat(),
            "dated_date": self.effective_dated_date.isoformat(),
            "maturity_date": self.maturity_date.isoformat(),
            "face_value": self.face_value,
            "coupon_rate": self.coupon_rate,
            "frequency": self.frequency.name,
            "day_count": self.day_count.value,
            "business_day_convention": self.business_day_convention.value,
            "stub_type": self.stub_type.value,
            "rating": self.rating,
        }

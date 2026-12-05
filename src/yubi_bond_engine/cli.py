"""End-to-end deterministic runner, invariant verifier, and throughput profiler."""

from __future__ import annotations

import argparse
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .batch_engine import VectorizedBatchEngine, generate_synthetic_portfolio
from .conventions import Compounding
from .elasticity import DemandElasticityModel, DemandSegment
from .market_data import MarketSnapshot, YieldCurve, generate_synthetic_market
from .pricing import AnalyticalPricingEngine, DecimalPricingEngine
from .schedule import build_schedule
from .term_sheet import BondTermSheet


def load_market(path: Path) -> MarketSnapshot:
    raw = json.loads(path.read_text(encoding="utf-8"))
    val_dt = date.fromisoformat(raw["valuation_date"])
    curve = YieldCurve.from_pillars(
        valuation_date=val_dt,
        pillars=[(float(t), float(r)) for t, r in raw["pillars"]],
        compounding=Compounding(raw.get("compounding", "CONTINUOUS")),
        interpolation=str(raw.get("interpolation", "LOG_LINEAR_DF")),
    )
    fwd_shift = float(raw.get("forward_shift_bps", 0.0))
    return MarketSnapshot(
        valuation_date=val_dt,
        discount_curve=curve,
        credit_spreads_bps={k: float(v) for k, v in raw.get("credit_spreads_bps", {}).items()},
        forward_curve=curve.parallel_shift(fwd_shift) if fwd_shift != 0.0 else curve,
    )


def load_bonds(path: Path) -> List[BondTermSheet]:
    raw_list = json.loads(path.read_text(encoding="utf-8"))
    return [BondTermSheet.from_dict(item) for item in raw_list]


def run_evaluation(
    market_path: Path,
    bonds_path: Path,
    benchmark_count: int = 2500,
    seed: int = 20261205,
) -> Dict[str, Any]:
    market = load_market(market_path)
    bonds = load_bonds(bonds_path)
    analytical = AnalyticalPricingEngine()
    batch_engine = VectorizedBatchEngine()

    print("=" * 94)
    print(" YUBI HIGH-PRECISION BOND PRICING ENGINE - DETERMINISTIC EVALUATION")
    print("=" * 94)
    print(f"Valuation Date : {market.valuation_date.isoformat()}")
    print(f"Sample Bonds   : {len(bonds)} instruments across 5 structures & 5 day-count conventions")
    print("-" * 94)
    header = (
        f"{'Bond ID':<24} {'Type':<11} {'Clean/100':>10} {'Accr/100':>9} "
        f"{'Dirty/100':>10} {'YTM%':>8} {'ModDur':>7} {'DV01/100':>8} {'Conv':>8}"
    )
    print(header)
    print("-" * 94)

    max_dec_parity_err = 0.0
    max_batch_parity_err = 0.0
    sample_results = []

    sample_batch = batch_engine.compile_batch(bonds, market)
    batch_out = batch_engine.price_compiled_batch(sample_batch, market)

    for idx, term in enumerate(bonds):
        res = analytical.price_from_market(term, market)
        sched = build_schedule(
            term,
            market.valuation_date,
            forward_curve=market.forward_curve,
            valuation_date=market.valuation_date,
        )
        dec_clean, _, _ = DecimalPricingEngine.price_from_yield_decimal(
            sched, Decimal(f"{res.ytm:.15f}")
        )
        dec_err = abs(float(dec_clean) - res.clean_price)
        batch_err = abs(float(batch_out.clean_prices[idx]) - res.clean_price)
        max_dec_parity_err = max(max_dec_parity_err, dec_err)
        max_batch_parity_err = max(max_batch_parity_err, batch_err)

        sample_results.append(res)
        scale = 100.0 / term.face_value
        print(
            f"{res.bond_id:<24} {term.bond_type.value:<11} {res.clean_price_per_100:10.4f} "
            f"{res.accrued_interest * scale:9.4f} {res.dirty_price_per_100:10.4f} "
            f"{res.ytm * 100.0:8.4f} {res.modified_duration:7.3f} "
            f"{res.dv01 * scale:8.4f} {res.convexity:8.2f}"
        )

    print("-" * 94)
    print(
        f"Parity Invariant Check -> Max |Decimal(50) - Float64|: {max_dec_parity_err:.3e} | "
        f"Max |Vectorized - Scalar|: {max_batch_parity_err:.3e}"
    )

    # Elasticity & Primary Issuance Auction Clearing
    anchor_bond = bonds[0]
    anchor_res = sample_results[0]
    segments = [
        DemandSegment("Pension_Insurance", base_demand=450.0, reference_price=anchor_res.clean_price,
                      price_elasticity_coeff=-0.85, yield_sensitivity_beta=14.0),
        DemandSegment("Mutual_Funds", base_demand=350.0, reference_price=anchor_res.clean_price,
                      price_elasticity_coeff=-1.35, yield_sensitivity_beta=22.0),
        DemandSegment("Wealth_HNI", base_demand=200.0, reference_price=anchor_res.clean_price,
                      price_elasticity_coeff=-1.75, yield_sensitivity_beta=28.0),
    ]
    elasticity_model = DemandElasticityModel(anchor_bond, market.valuation_date, segments)
    quote_ref = elasticity_model.evaluate(anchor_res.clean_price)
    clear_800 = elasticity_model.solve_clearing_price(800.0)
    clear_1200 = elasticity_model.solve_clearing_price(1200.0)

    print("\n" + "=" * 94)
    print(f" PRICE ELASTICITY OF DEMAND & AUCTION CLEARING ({anchor_bond.bond_id})")
    print("=" * 94)
    print(
        f"Ref Clean Price: {quote_ref.clean_price:.4f} | YTM: {quote_ref.ytm*100:.4f}% | "
        f"Demand: {quote_ref.total_demand:.2f} | Point e_P: {quote_ref.price_elasticity:.4f} | "
        f"Point e_y: {quote_ref.yield_elasticity:.4f}"
    )
    print(
        f"Supply =  800.0 -> Clearing Clean: {clear_800.clearing_clean_price:.4f} | "
        f"Clearing YTM: {clear_800.clearing_ytm*100:.4f}% | Proceeds: {clear_800.issuance_proceeds:.2f}"
    )
    print(
        f"Supply = 1200.0 -> Clearing Clean: {clear_1200.clearing_clean_price:.4f} | "
        f"Clearing YTM: {clear_1200.clearing_ytm*100:.4f}% | Proceeds: {clear_1200.issuance_proceeds:.2f}"
    )

    # Out-of-sample Stress & High-Throughput Benchmark
    oos_market = generate_synthetic_market(seed=seed, valuation_date=market.valuation_date)
    syn_bonds = generate_synthetic_portfolio(
        count=benchmark_count, seed=seed, valuation_date=market.valuation_date
    )
    compiled = batch_engine.compile_batch(syn_bonds, oos_market)
    bench_stats = batch_engine.benchmark_latency_percentiles(compiled, oos_market, repeats=25)
    base_val = batch_engine.price_compiled_batch(compiled, oos_market)

    shocked_up = MarketSnapshot(
        valuation_date=oos_market.valuation_date,
        discount_curve=oos_market.discount_curve.parallel_shift(100.0),
        credit_spreads_bps=oos_market.credit_spreads_bps,
        forward_curve=oos_market.forward_curve,
    )
    up_val = batch_engine.price_compiled_batch(compiled, shocked_up)
    all_monotone_down = bool(np.all(up_val.dirty_prices < base_val.dirty_prices))

    print("\n" + "=" * 94)
    print(f" OUT-OF-SAMPLE STRESS & THROUGHPUT BENCHMARK ({benchmark_count} HETEROGENEOUS BONDS)")
    print("=" * 94)
    print(
        f"Schedule Compile Time : {compiled.compile_time_ms:.2f} ms\n"
        f"Batch Reprice p50     : {bench_stats['p50_batch_ms']:.3f} ms "
        f"({bench_stats['p50_per_bond_us']:.3f} us/bond)\n"
        f"Batch Reprice p95     : {bench_stats['p95_batch_ms']:.3f} ms\n"
        f"Batch Reprice p99     : {bench_stats['p99_batch_ms']:.3f} ms "
        f"({bench_stats['p99_per_bond_us']:.3f} us/bond)\n"
        f"Sustained Throughput  : {bench_stats['throughput_bonds_per_sec']:,.0f} bonds/sec\n"
        f"+100bp Shock Invariant: All prices strictly decrease = {all_monotone_down}"
    )
    print("=" * 94)

    return {
        "max_decimal_parity_error": max_dec_parity_err,
        "max_batch_parity_error": max_batch_parity_err,
        "elasticity_ref": quote_ref.price_elasticity,
        "clearing_monotone": clear_1200.clearing_clean_price <= clear_800.clearing_clean_price,
        "stress_monotone_down_on_plus_100bp": all_monotone_down,
        "benchmark": bench_stats,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Yubi High-Precision Bond Pricing Engine CLI")
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--market", type=Path, default=root / "data" / "sample_market.json")
    parser.add_argument("--bonds", type=Path, default=root / "data" / "sample_bonds.json")
    parser.add_argument("--benchmark-count", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=20261205)
    args = parser.parse_args()
    run_evaluation(
        market_path=args.market,
        bonds_path=args.bonds,
        benchmark_count=args.benchmark_count,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

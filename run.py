"""Single-command end-to-end execution script (tests + evaluation + benchmark)."""

from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path


def main() -> int:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent
    src_path = str(root / "src")
    if src_path not in sys.path:
        sys.path.insert(0, src_path)

    print("[1/2] Running automated unit, edge-case, and invariant verification suite...")
    suite = unittest.defaultTestLoader.discover(start_dir=str(root / "tests"), pattern="test_*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        print("FAILED: Invariant/unit test suite did not pass.")
        return 1

    print("\n[2/2] Running deterministic valuation, elasticity, and out-of-sample stress benchmark...")
    from yubi_bond_engine.cli import run_evaluation

    summary = run_evaluation(
        market_path=root / "data" / "sample_market.json",
        bonds_path=root / "data" / "sample_bonds.json",
        benchmark_count=2500,
        seed=20261205,
    )
    elapsed = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s (limit: 180.0s).")
    if not summary["stress_monotone_down_on_plus_100bp"] or not summary["clearing_monotone"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

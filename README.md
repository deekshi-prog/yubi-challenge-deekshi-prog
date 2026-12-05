# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

Deterministic, institutional-grade fixed-income pricing, schedule generation, risk analytics, and price-elasticity engine built for **Yubi Engineering Campus Challenge (Problem Statement 1)**.

## Repository Architecture

```text
yubi-challenge-bond-pricing/
├── README.md                 # Architectural flow & one-command execution instructions
├── SUBMISSION.md             # Concise technical write-up (<= 800 words)
├── Dockerfile                # Reproducible Python 3.12.7-slim container
├── pyproject.toml            # Strictly pinned project metadata (numpy==2.5.1)
├── requirements.txt          # Pinned runtime dependencies
├── Makefile                  # run / test / bench / docker-run targets
├── run.py                    # Single-command end-to-end verification & benchmark entrypoint
├── data/
│   ├── sample_market.json    # Sample zero curve, credit spreads, and forward curve shift
│   └── sample_bonds.json     # Multi-structure sample bond portfolio
├── src/yubi_bond_engine/
│   ├── conventions.py        # Day-count, BDC, frequency, stub enums & HolidayCalendar
│   ├── day_count.py          # ACT/360, ACT/365F, ACT/ACT_ISDA, ACT/ACT_ICMA, 30/360_US, 30E/360
│   ├── market_data.py        # Log-linear DF YieldCurve, key-rate/parallel shifts, Nelson-Siegel generator
│   ├── term_sheet.py         # Strictly validated BondTermSheet schema
│   ├── schedule.py           # Anchor-stepped cash-flow schedules, stubs, amortizing, step-up, ex-div
│   ├── pricing.py            # 50-digit DecimalPricingEngine + float64 AnalyticalPricingEngine
│   ├── elasticity.py         # Multi-segment price/yield elasticity & auction clearing solver
│   ├── batch_engine.py       # Vectorized NumPy batch compiler, YTM solver & latency profiler
│   └── cli.py                # Deterministic CLI evaluator & stress runner
└── tests/
    ├── test_day_count.py
    ├── test_schedule_and_accrued.py
    ├── test_pricing_invariants.py
    └── test_elasticity_and_stress.py
```

## Architectural Execution Flow

```text
MarketSnapshot (YieldCurve + Credit Spreads) + BondTermSheet[]
        │
        ▼
[1] Schedule Compiler (schedule.py + day_count.py + conventions.py)
        │  Anchor-stepped periods, stubs, EOM, BDC rolling, ex-div, 50-digit Decimal accrual
        ▼
[2] Dual-Precision Pricing & Risk Kernels
        ├── DecimalPricingEngine (50-digit Decimal parity oracle)
        ├── AnalyticalPricingEngine (Scalar float64: Clean/Dirty, YTM, Z-spread, ModDur, DV01, Conv)
        └── VectorizedBatchEngine (Contiguous NumPy (N,M) matrices + batched Newton-Bisection)
        │
        ▼
[3] Demand Elasticity & Auction Clearing (elasticity.py)
        │  Chain-rule point e_P, yield elasticity e_y, clearing price P* where Q(P*) == Supply
        ▼
[4] Automated Invariant Suite + Out-of-Sample Stress Report
```

## One-Command Execution Routine

Runs the full 21-test invariant/unit suite, sample portfolio valuation, Decimal/Vectorized parity verification, demand elasticity clearing, and a 2,500-bond out-of-sample stress benchmark in **~2 seconds** (well within the 3-minute budget):

### Option A — Docker (Recommended for Isolated Reproducibility)
```bash
docker build -t yubi-bond-pricing . && docker run --rm yubi-bond-pricing
```

### Option B — Make
```bash
make run
```

### Option C — Direct Python
```bash
python run.py
# (On Windows with Python Launcher: py run.py)
```

### Additional Commands
```bash
# Run only the automated invariant & unit test suite
python -m unittest discover -s tests -p "test_*.py" -v

# Run a 10,000-bond out-of-sample throughput benchmark
PYTHONPATH=src python -m yubi_bond_engine.cli --benchmark-count 10000
```

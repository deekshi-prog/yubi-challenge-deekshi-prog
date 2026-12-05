**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** KOTHA LAKSHMI DEEKSHITHA
**Institution & Roll Identifier:** VELLORE INSTITUTE OF TECHNOLOGY (AMARAVTHI) | 23bce20012
**GitHub Repository Link:** https://github.com/deekshi-prog/yubi-challenge-deekshi-prog
**Target Commit Hash:** 40097ce6a7080e49f2701afe9df068e86b29981a

---

### 1. Problem Definition
Institutional debt platforms require a deterministic, sub-millisecond bond pricing engine capable of handling heterogeneous term sheets (fixed, zero-coupon, step-up, amortizing, floating-rate), market yield/credit curves, exact day-count and business-day conventions, coupon stub/ex-dividend schedules, and primary-issuance price elasticity of demand without floating-point drift or solver divergence.

### 2. Solution Approach with usecase
1. **Market Ingestion:** Load or generate zero-rate term structures (`YieldCurve`) and rating credit spreads (`MarketSnapshot`).
2. **Term-Sheet Validation:** Parse securities into immutable `BondTermSheet` objects rejecting invalid dates, notionals, or amortization weights.
3. **Schedule Generation:** Build anchor-stepped accrual periods, stub placements, business-day adjustments, and 50-digit `Decimal` accrued interest (including negative ex-dividend accrual).
4. **Valuation & Risk:** Price instruments off discount curves or YTM, solving inverse YTM/Z-spread and computing Macaulay/Modified Duration, DV01, and Convexity.
5. **Issuance Clearing:** Couple demand segments to bond math to compute price/yield elasticities and solve market-clearing prices for target supply.
- **Decision Trade-off:** Separated schedule compilation from vectorized NumPy repricing so live market ticks revalue large portfolios without regenerating calendar dates.

### 3. User Interface Design wherever applicable
Delivered as a reproducible CLI (`run.py` / `yubi_bond_engine.cli`) and modular Python API outputting aligned valuation tables (Clean/100, Accrued/100, Dirty/100, YTM%, ModDur, DV01/100, Convexity), elasticity clearing metrics, parity diagnostics, and batch latency percentiles.

### 4. System Architecture & Technical Approach
- **Curve Formulation:** Log-linear discount factor interpolation $DF(t) = \exp(\text{lerp}(\ln DF_i, \ln DF_{i+1}))$ preserves positive forward rates; flat zero-rate extrapolation prevents boundary artifacts.
- **Pricing & Solver:** Dirty price $P(y) = \sum_i CF_i (1 + y/m)^{-m t_i}$. Inverse YTM and Z-spread use safeguarded Newton-Raphson with bracketed bisection fallback (`tol = 1e-12`), guaranteeing convergence across negative and distressed yields.
- **Data Structures:** Dual-tier architecture combining a 50-digit `DecimalPricingEngine` oracle (`ROUND_HALF_EVEN`) with a contiguous NumPy `(N, M)` matrix compiler (`VectorizedBatchEngine`) for SIMD batch discounting and parallelized root-finding.
- **Elasticity Model:** Multi-segment demand $Q_k(P) = Q_{0,k}(P/P_{\text{ref}})^{\alpha_k}\exp(\beta_k(y(P)-y_{\text{ref}}))$ computes exact chain-rule point elasticity $\varepsilon_P = \alpha_k + \beta_k P / (dP/dy)$ and clears supply via bisection.

### 5. Invariants, Concurrency & Edge Conditions
- **Core Invariants Enforced:**
  - Clean + Accrued = Dirty accounting identity.
  - Price–YTM and Curve–Z-Spread round-trip parity ($< 10^{-8}$).
  - Amortizing principal conservation ($\sum \text{redemptions} = \text{Face} \times \text{RedemptionPrice}/100$).
  - Strict yield monotonicity ($\partial P/\partial y < 0$), positive convexity ($C > 0$), key-rate partition of unity ($\sum w_j(t) = 1$), and law of demand ($\varepsilon_P < 0$).
- **Edge Cases Tested:** Leap-year splits (`ACT/ACT_ISDA`), `30/360_US` Feb 28/29 EOM rules, `MODIFIED_FOLLOWING` month-end rollback, short/long front stubs, negative ex-dividend accrued interest, and extreme yields (`-2%` to `+40%`).
- **Concurrency:** Stateless, immutable dataclasses (`frozen=True`) and local `Decimal` contexts eliminate shared mutable state.

### 6. Empirical Benchmarks & Performance Metrics
Executed on Python 3.12.0 (64-bit, `numpy==2.5.1`, Windows 11 x64) with seeded out-of-sample Nelson-Siegel curves and 2,500 heterogeneous bonds across all 5 structures and 6 day-count conventions:
- **Invariant Suite:** 21/21 tests passing in `0.470s` (full end-to-end run: `1.79s`).
- **Numerical Parity:** Max `|Decimal(50) - Float64|` = `7.958e-13`; Max `|Vectorized - Scalar|` = `1.421e-14`.
- **Throughput & Latency (2,500 bonds):** Schedule compile `557.79 ms`; Reprice `p50 = 19.025 ms` (`7.610 us/bond`), `p95 = 20.609 ms`, `p99 = 22.039 ms` (`8.815 us/bond`); **131,403 bonds/sec** sustained.

### 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** Padding `(N, M)` matrices trades $O(N \cdot M_{\max})$ memory for branch-free SIMD speed; pure Python schedule generation trades single-time compile latency (`~0.22 ms/bond`) for zero native-toolchain fragility across platforms.
- **10× Scale Bottlenecks & Remediation:** At 25,000+ bonds or 100-year monthly schedules, Python-loop schedule compilation and dense `(N, M)` padding memory dominate. Remediation: compile `schedule.py` in Cython/Rust (PyO3) and use CSR sparse cash-flow arrays (`indptr`, `times`, `cfs`) with multi-process curve-tick workers.

### 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Antigravity AI coding assistant (Gemini).
- **Flawed AI Logic Diagnosed & Fixed:**
  1. *Iterative Month-Stepping Drift:* Initial date generation stepped periods via repeated `add_months(cur, m)`, causing bonds anchored on the 30th/31st to silently clamp to the 28th after crossing February. Diagnosed and fixed by stepping from a fixed anchor (`add_months(anchor, k * m)`) in `day_count.py` and `schedule.py`.
  2. *Key-Rate Wing Boundary Bug:* Initial `key_rate_shift` hard-clamped weights to `0` at `left_tenor=0` and `right_tenor=100`, breaking the partition-of-unity invariant ($\sum w_j < 1$) at short (`0.25Y`) and long (`30Y`) tenors. Replaced with flat outer wings (`None`) and verified via `test_key_rate_partition_of_unity_invariant`.

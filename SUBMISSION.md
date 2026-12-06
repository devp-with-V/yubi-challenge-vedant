# Problem 2 Submission: Illiquid Fixed-Income Valuation Engine

- **Problem**: Problem 2 — Illiquid Fixed-Income Valuation Engine
- **Candidate**: Vedant Tendulkar
- **Institution**: VIT Bhopal | Roll: `<ROLL_NO>`
- **Repository**: https://github.com/devp-with-V/yubi-challenge-vedant
- **Target Commit**: `<COMMIT_HASH>`

## 1. Problem & Approach
Illiquid corporate bonds lack continuous quotes, making point-only pricing unreliable. We build a deterministic valuation engine that predicts credit spreads in basis points, maps spread intervals monotonically to clean prices via dated cashflow discounting, and calibrates prediction intervals with conformal prediction.

## 2. Architecture & Data Discipline
Pipeline: `config/default.yaml -> SyntheticSource -> issuer_splits -> ComparablePricer / SpreadGBM -> Conformal -> evaluation`.
- **Synthetic truth**: Data is synthetic (`15,019` bonds, `400` issuers) and parameterized by aggregate BSE illiquidity statistics (`data/derived/bse_illiquid_stats.json`). Equity-derived BSE stats are used solely for realistic staleness/liquidity calibration; raw BSE CSVs stay private under `data/raw/`.
- **Issuer-disjoint splits**: `9026` train (`240` issuers), `2996` calibration (`80` issuers), `2997` test (`80` issuers). Calibration rows never enter model fitting or test metrics.

## 3. Pricing & Monotonicity
`src/yubi_p2/pricing/cashflows.py` constructs dated coupon schedules with prorated final stubs and discounts cashflows using a Nelson-Siegel curve plus continuous spread. Strict monotonicity in spread maps `[L, U]` directly to `[price(U), price(L)]` with identical coverage.

## 4. Models & Uncertainty Calibration (Docker Source of Truth)
- **Point accuracy (test)**: `ComparablePricer` spread MAE `29.58` bps (`37.40` RMSE), price MAE `1.450`; `SpreadGBM` spread MAE `20.30` bps (`25.43` RMSE), price MAE `0.996` (`1.362` RMSE).
- **Intervals at nominal `0.90` (test)**:
  - `gaussian`: `0.886` coverage, `81.04` bps width, `105.94` interval score.
  - `quantile` (`QuantileGBM` `0.05`/`0.95`): under-covers nominal at `0.882` (`85.80` bps width, `112.88` IS) because uncalibrated training quantiles lack finite-sample residual correction.
  - `split`: `0.881` coverage, `79.74` bps width, `106.16` IS, `2.65` pinball.
  - `normalized` (5-fold GroupKFold OOF train scale): `0.886` coverage, `81.99` bps width, `106.96` IS.
- **Reliability `[0.80, 0.90, 0.95]`**: `split` `[0.789, 0.881, 0.939]`; `normalized` `[0.784, 0.886, 0.945]`.
- **Breakdowns (`split` at `0.90`)**: liquidity `{high: 0.880, medium: 0.877, low: 0.886}`; maturity `{short: 0.855, medium: 0.894, long: 0.883}`; rating `{AAA: 0.878, AA: 0.878, A: 0.893, BBB: 0.885, BB: 0.870}`.

## 5. Distribution Shift, Heavy-Tail Stress & Exchangeability Limits
Conformal's finite-sample guarantee assumes exchangeability. On the `shifted` set (`+65 + 1.5*maturity` bps jump + unseen sector, spread MAE `71.31` bps), exchangeability breaks: static `split` drops to `0.112` (`735.29` IS). `AdaptiveConformal` (`lr=0.02`) widens intervals to `150.11` bps and lifts coverage to `0.574` (`297.03` IS), still far below `0.90` because bounded online `alpha` updates lag a large sustained mean shift.
On the exchangeable `heavy_tail` stress set (Student-t `df=3`, spread MAE `29.98` bps), `gaussian` gets `0.880` (`117.86` bps), `split` gets `0.868` (`111.89` bps, within issuer-cluster binomial tolerance), and `normalized` gets `0.878` (`132.61` bps).

## 6. Performance, CLI & 10x Scale
- **Docker runtime**: `25.61s` (`config/default.yaml`, seed `20261205`).
- **Benchmark**: latency `p50=7.83 ms`, `p95=8.79 ms`, `p99=8.99 ms`; throughput `125.4` (single) / `76895.9` bonds/s (batch); peak memory `1.650 MB` (Python-traced only, excludes LightGBM native memory).
- **Single-bond CLI (`cli.py price`)**: outputs point price, confidence interval, spread, and LightGBM SHAP top drivers.
- **10x scale (~150k bonds)**: bottlenecks are 5-fold GroupKFold OOF training, sequential `QuantileGBM` fits, and Python `itertuples` cashflow discounting; fixes are vectorized NumPy discounting, capped OOF subsample for scale estimation, and multi-threaded LightGBM (`n_jobs`).

## 7. Verification
`docker run --rm yubi-p2 python -m pytest -q -rs` passes **27 passed, 0 skipped, 0 failed** in `7.06s` (including Hypothesis). `ruff check` passes cleanly.

## 8. AI Tools & Audit Log
Tools used: **Codex**, **Antigravity**, **Claude**. Real flaws caught in `docs/AI_AUDIT_LOG.md`:
1. **`NormalizedConformal` calibration leakage (Codex)**: `fit()` trained `scale_model` and scored `residual / scale` in-sample on `calibration`, causing `0.700` held-out coverage. Fixed via 5-fold GroupKFold OOF `train` residuals (`0.886` coverage).
2. **`AdaptiveConformal` missing `update()` (Codex)**: shifted loop omitted `adaptive.update()`, giving static `0.261` coverage. Fixed by wiring online updates (`0.574` coverage on 15k).
3. **`Protocol` import error (Codex)**: imported from `collections.abc` instead of `typing`, breaking Python 3.12 test collection.

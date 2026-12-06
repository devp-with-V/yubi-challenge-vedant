# Problem 2 Submission: Illiquid Fixed-Income Valuation Engine

## 1. Problem & Approach
Illiquid corporate bonds lack continuous market quotes, making point-only pricing unreliable for risk and trading. We build a deterministic, config-driven valuation engine that predicts credit spreads in basis points, maps spread intervals monotonically to clean prices via dated cashflow discounting, and calibrates finite-sample prediction intervals using conformal prediction.

## 2. Architecture & Data Discipline
Pipeline flow: `config/default.yaml -> SyntheticSource -> issuer_splits -> ComparablePricer / SpreadGBM -> SplitConformal / NormalizedConformal / AdaptiveConformal -> evaluation`.
- **No raw data leakage**: The supplied BSE dataset is kept private under `data/raw/` (gitignored). `scripts/derive_real_stats.py` extracts only aggregate illiquidity statistics into `data/derived/bse_illiquid_stats.json`.
- **Issuer-disjoint partitions**: `issuer_splits` partitions whole issuers (`9026` train / `240` issuers, `2996` calibration / `80` issuers, `2997` test / `80` issuers; total `15,019` bonds across `400` issuers). Calibration rows are never used in model fitting or test metrics.

## 3. Pricing & Monotonicity
`src/yubi_p2/pricing/cashflows.py` builds exact dated coupon schedules with prorated final stubs and discounts each cashflow using a Nelson-Siegel risk-free curve plus continuous spread. Because price is strictly decreasing in spread, calibrated spread intervals `[L, U]` map to `[price(U), price(L)]` with identical coverage.

## 4. Models & Uncertainty Calibration (Docker Source of Truth)
- **Comparable baseline (`ComparablePricer`)**: Issuer-safe nearest-neighbor baseline achieves `29.58` bps spread MAE (`37.40` bps RMSE) and `1.450` price MAE on held-out test.
- **Point model (`SpreadGBM`)**: LightGBM (with deterministic sklearn fallback) achieves `20.30` bps spread MAE (`25.43` bps RMSE) and `0.996` price MAE (`1.362` RMSE).
- **Intervals at nominal `0.90` (held-out test)**:
  - `gaussian` (homoscedastic `1.645 * std`): coverage `0.886`, width `81.04` bps, interval score `105.94`.
  - `quantile` (`QuantileGBM` at `0.05`/`0.95`): coverage `0.882`, width `85.80` bps, interval score `112.88`.
  - `split` (`SplitConformal`): coverage `0.881`, width `79.74` bps, interval score `106.16`, pinball `2.65`.
  - `normalized` (`NormalizedConformal` with 5-fold GroupKFold OOF train scale): coverage `0.886`, width `81.99` bps, interval score `106.96`, pinball `2.67`.
- **Reliability across `[0.80, 0.90, 0.95]`**: `split` achieves `[0.789, 0.881, 0.939]` (widths `[63.43, 79.74, 96.53]` bps); `normalized` achieves `[0.784, 0.886, 0.945]` (widths `[64.29, 81.99, 100.19]` bps) (`results/reliability.png`).
- **Group breakdowns (`split` at `0.90`)**: liquidity `{high: 0.880, medium: 0.877, low: 0.886}`; maturity `{short: 0.855, medium: 0.894, long: 0.883}`; rating `{AAA: 0.878, AA: 0.878, A: 0.893, BBB: 0.885, BB: 0.870}`.

## 5. Distribution Shift, Heavy-Tail Stress & Adaptive Monitor
- On the `shifted` test set (spread MAE `71.31` bps), static `split` coverage drops to `0.112` (interval score `735.29`). `AdaptiveConformal` (`learning_rate=0.02`) updates `alpha` online, widening mean width to `150.11` bps and recovering coverage to `0.574` (interval score `297.03`, pinball `7.43`).
- On the `heavy_tail` stress set (Student-t, `df=3` residuals, spread MAE `29.98` bps), `gaussian` achieves `0.880` (`117.86` bps), `split` achieves `0.868` (`111.89` bps, within issuer-cluster binomial tolerance), and `normalized` achieves `0.878` (`132.61` bps).

## 6. Performance, CLI & Reproducibility
- **Docker end-to-end runtime**: `25.61s` (`config/default.yaml`, seed `20261205`).
- **Inference benchmark (Docker held-out test)**: single-row latency `p50=7.83 ms`, `p95=8.79 ms`, `p99=8.99 ms`; throughput `125.4` bonds/s (single) and `76895.9` bonds/s (batch); peak memory `1.650 MB` (Python-traced only, excludes LightGBM native memory).
- **Single-bond CLI (`cli.py price`)**: outputs point price, confidence interval, spread, and LightGBM SHAP top drivers.
- **Determinism**: Two consecutive `docker run --rm yubi-p2` runs produce identical outputs apart from runtime/latency lines.

## 7. Verification
`docker run --rm yubi-p2 python -m pytest -q` passes all `27` tests (unit, CLI `price`, invariant, heavy-tail binomial, edge-case, submission word-count, and Hypothesis property tests).

## 8. AI Tools & Audit Log
Tools used: **Codex**, **Antigravity**, and **Claude**.
Logged AI-introduced flaw from `docs/AI_AUDIT_LOG.md`:
- **NormalizedConformal in-sample calibration leakage (Codex)**: `NormalizedConformal.fit` originally fit `scale_model` on `calibration_frame` and scored `self.scores = residual / scale` in-sample on the same rows, causing severe overfitting and `0.700` held-out coverage at nominal `0.90`. Caught during Phase 5 sanity-gate verification and fixed by training `scale_model` on issuer-grouped 5-fold out-of-fold `train` residuals, restoring held-out coverage to `0.886` (`15,019`-bond Docker run).

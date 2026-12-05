# Problem 2 Submission: Illiquid Fixed-Income Valuation Engine

## 1. Problem & Approach
Illiquid corporate bonds lack continuous market quotes, making point-only pricing unreliable for risk and trading. We build a deterministic, config-driven valuation engine that predicts credit spreads in basis points, maps spread intervals monotonically to clean prices via dated cashflow discounting, and calibrates finite-sample prediction intervals using conformal prediction.

## 2. Architecture & Data Discipline
Pipeline flow: `config/default.yaml -> SyntheticSource -> issuer_splits -> ComparablePricer / SpreadGBM -> SplitConformal / NormalizedConformal / AdaptiveConformal -> evaluation`.
- **No raw data leakage**: The supplied BSE dataset is kept private under `data/raw/` (gitignored). `scripts/derive_real_stats.py` extracts only aggregate illiquidity statistics into `data/derived/bse_illiquid_stats.json`.
- **Issuer-disjoint partitions**: `issuer_splits` partitions whole issuers (`608` train / `108` issuers, `168` calibration / `36` issuers, `213` test / `36` issuers; total `989` bonds). Calibration rows are never used in model fitting or test metrics.

## 3. Pricing & Monotonicity
`src/yubi_p2/pricing/cashflows.py` builds exact dated coupon schedules with prorated final stubs and discounts each cashflow using a Nelson-Siegel risk-free curve plus continuous spread. Because price is strictly decreasing in spread, calibrated spread intervals `[L, U]` map to `[price(U), price(L)]` with identical coverage.

## 4. Models & Uncertainty Calibration
- **Comparable baseline (`ComparablePricer`)**: Issuer-safe nearest-neighbor baseline achieves `32.30` bps spread MAE (`39.08` bps RMSE) and `1.696` price MAE on held-out test.
- **Point model (`SpreadGBM`)**: LightGBM (with deterministic sklearn fallback) achieves `24.23` bps spread MAE (`30.40` bps RMSE) and `1.196` price MAE (`1.658` RMSE).
- **Intervals at nominal `0.90` (held-out test)**:
  - `gaussian` (homoscedastic `1.645 * std`): coverage `0.930`, width `109.30` bps, interval score `127.65`.
  - `quantile` (`QuantileGBM` at `0.05`/`0.95`): uncalibrated coverage `0.784`, width `90.92` bps, interval score `148.05`.
  - `split` (`SplitConformal`): coverage `0.925`, width `106.60` bps, interval score `126.90`, pinball `3.17`.
  - `normalized` (`NormalizedConformal` with 5-fold GroupKFold OOF train scale): coverage `0.930`, width `140.21` bps, interval score `160.03`.
- **Reliability across `[0.80, 0.90, 0.95]`**: `split` achieves `[0.826, 0.925, 0.981]`; `normalized` achieves `[0.784, 0.930, 0.962]` (`results/reliability.png`).
- **Group breakdowns (`split` at `0.90`)**: liquidity `{high: 0.930, medium: 0.930, low: 0.915}`; maturity `{short: 0.868, medium: 0.932, long: 0.939}`; rating `{AAA: 0.895, AA: 0.915, A: 0.950, BBB: 0.919, BB: 0.941}`.

## 5. Distribution Shift & Adaptive Monitor
On the `shifted` test set (spread MAE `76.64` bps), static `split` coverage drops to `0.261` (interval score `651.81`). `AdaptiveConformal` (`learning_rate=0.02`) updates `alpha` online, widening mean width to `181.22` bps and recovering coverage to `0.654` (interval score `328.40`).

## 6. Performance & Reproducibility
- **End-to-end runtime**: `4.99s` (`config/default.yaml`, seed `20261205`).
- **Inference benchmark (`cli.py bench`)**: single-row latency `p50=20.73 ms`, `p95=24.64 ms`, `p99=25.56 ms`; throughput `48.1` bonds/s (single) and `9837.2` bonds/s (batch); peak Python traced memory `0.304 MB`.
- **Determinism**: Two consecutive runs produce identical `results/metrics.md` outputs apart from runtime/latency lines.

## 7. Verification
`python -m pytest -q` passes `24` tests (23 unit/invariant/edge tests + 1 word-count test; 1 Hypothesis property test skipped locally where Hypothesis is not installed, enabled via `requirements.txt` in Docker). Tests verify interval containment, nesting across `[0.80, 0.90, 0.95]`, binomial coverage tolerance, issuer disjointness, strict price monotonicity, and edge cases (unseen issuer, zero coupon, extreme maturity, NaNs).

## 8. AI Tools & Audit Log
Tools used: **Codex**, **Antigravity**, and **Claude**.
Logged AI-introduced flaw from `docs/AI_AUDIT_LOG.md`:
- **NormalizedConformal in-sample calibration leakage (Codex)**: `NormalizedConformal.fit` originally fit `scale_model` on `calibration_frame` and scored `self.scores = residual / scale` in-sample on the same rows, causing severe overfitting and `0.700` held-out coverage at nominal `0.90`. Caught during Phase 5 sanity-gate verification and fixed by training `scale_model` on issuer-grouped 5-fold out-of-fold `train` residuals, restoring held-out coverage to `0.930`.

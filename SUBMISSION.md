# Problem 2 - Illiquid Asset Valuation & Uncertainty Calibration

- **Candidate**: Vedant Tendulkar
- **Institution & Roll**: VIT Bhopal | 23BSA10114
- **Repository**: https://github.com/devp-with-V/yubi-challenge-vedant
- **Target Commit Hash**: `b9226db7b107c984d3aef90783fa5b255268da7a`

## 1. Problem Definition
Illiquid corporate bonds trade infrequently with noisy, stale, or missing quotes. Point predictions hide tail risk, so desks need calibrated price intervals with explicit guarantees and failure modes.

## 2. Solution Approach
From the user's view, the workflow takes three steps:
1. **Generate/load bonds**: `SyntheticSource` builds `15,019` bonds across `400` issuers (`9026` train / `240` issuers, `2996` calibration / `80` issuers, `2997` test / `80` issuers), parameterized by aggregate BSE illiquidity stats (`data/derived/bse_illiquid_stats.json`; equity data used only for realism).
2. **Price a bond with interval**: `cli.py price` returns point price, spread, confidence interval, and top drivers.
3. **Read the report**: `cli.py run` writes `results/metrics.md` and `results/reliability.png`.

Trade-offs: synthetic truth enables measurable coverage without fabricating fair values; reserving 20% of issuers for calibration trades training size for finite-sample coverage.

## 3. User Interface Design
Single-bond CLI (`python -m yubi_p2.cli price --coupon 0.08 --maturity-years 6.5 --rating BBB --sector industrials --coverage 0.90`) prints JSON:
```json
{"coverage_level": 0.9, "point_price": 95.9983, "price_interval": [94.0504, 97.9929],
 "point_spread_bps": 220.42, "spread_interval_bps": [180.54, 260.29],
 "top_drivers": [{"feature": "rating", "contribution_bps": 38.77}, {"feature": "seniority", "contribution_bps": -11.516}]}
```
Full runs (`make run` / `make docker-run`) write `results/metrics.md` and `results/reliability.png`.

## 4. System Architecture & Technical Approach
`config -> SyntheticSource -> issuer_splits -> ComparablePricer / SpreadGBM -> Conformal -> evaluation`.
- **Spread target & monotone pricing**: Predicting credit spread isolates issuer/liquidity risk; dated cashflow discounting (`curve + continuous spread`, prorated stubs) maps `[L, U]` spreads monotonically to `[price(U), price(L)]`.
- **Issuer-disjoint splits**: Whole-issuer splits test unseen issuers (`80` calibration issuers).
- **Models & conformal**: `SpreadGBM` beats `ComparablePricer` (`20.30` vs `29.58` bps MAE). `SplitConformal` uses `ceil((n+1)*(1-alpha))/n` for marginal coverage under issuer-level exchangeability; `NormalizedConformal` scales intervals via 5-fold GroupKFold OOF train residuals; `AdaptiveConformal` tracks shift via online `alpha` updates.

## 5. Invariants, Concurrency & Edge Conditions
Verified across `28` Docker tests (including Hypothesis):
- `lower <= point <= upper` in spread/price space; nested intervals across `[0.80, 0.90, 0.95]`.
- Price positive, finite, and strictly decreasing in spread; issuer-disjoint splits; fixed-seed determinism.
- Fitted models and split/normalized calibrators are immutable, so batch scoring is thread-safe; `AdaptiveConformal` holds per-stream state and is not shared across threads.
- Edge cases tested: unseen issuer/sector, zero coupon, extreme maturities (`0.1`, `45.0` yrs), and `NaN` features.

## 6. Empirical Benchmarks
Docker (`python:3.11.10-slim-bookworm`, CPU, seed `20261205`, `15,019` bonds / `400` issuers, runtime about `25s`):

| Method (held-out test) | 0.80 cov (width) | 0.90 cov (width) | 0.95 cov (width) |
|---|---:|---:|---:|
| Split Conformal | 0.789 (63.43) | 0.881 (79.74) | 0.939 (96.53) |
| Normalized Conformal | 0.784 (64.29) | 0.886 (81.99) | 0.945 (100.19) |

At `0.90`, coverage is slightly under nominal (`0.881` split, issuer-bootstrap 95% CI `[0.838, 0.919]`; `0.886` normalized, CI `[0.845, 0.923]`); the guarantee is marginal with issuer-level exchangeability across `80` calibration issuers. `Gaussian` achieves `0.886` (`81.04` bps); `QuantileGBM` is on par (`0.882`, `85.80` bps) but has no guarantee.
- **Shifted** (MAE `71.31` bps): exchangeability breaks; static `split` drops to `0.112` and `adaptive` reaches `0.574` (`150.11` bps), still far below nominal due to bounded `lr=0.02` updates lagging a large shift.
- **Heavy-tail (`df=3`)**: methods are comparable (`0.880` gaussian / `117.86` bps, `0.868` split / `111.89` bps, `0.878` normalized / `132.61` bps); conformal's value is its distribution-free guarantee.
- **Latency/throughput**: single `p50/p95/p99` about `8.2 / 9.2 / 9.5 ms`; throughput about `120` (single) / `75,000` bonds/s (batch); peak Python-traced memory `1.546 MB` (excludes LightGBM native memory).

## 7. Trade-Off Analysis & Scalability Limits
At 10x scale (~150k bonds), bottlenecks are 5-fold GroupKFold OOF training, sequential `QuantileGBM` fits, and Python `itertuples` cashflow discounting. Fixes: vectorize NumPy discounting, subsample OOF folds, and parallelize LightGBM (`n_jobs`).

## 8. AI Assistance Audit Log
Tools used: **Codex**, **Antigravity**, **Claude**. Real flaws from `docs/AI_AUDIT_LOG.md`:
1. **`NormalizedConformal` leakage (Codex)**: `fit()` scored `scale_model` in-sample on `calibration`, causing `0.700` coverage on the earlier small dataset; fixed via 5-fold OOF `train` residuals (`0.886` on 15k).
2. **`AdaptiveConformal` missing `update()` (Codex)**: shifted loop omitted online updates; fixed (`0.574` coverage on 15k).
3. **`Protocol` import (Codex)**: imported from `collections.abc` instead of `typing`, which broke test collection.

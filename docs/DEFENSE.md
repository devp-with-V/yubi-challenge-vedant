# Defense Notes (15 Questions)

## 1. Why conformal prediction over Gaussian intervals?
Gaussian intervals (`1.645 * std`) assume symmetric, homoscedastic normal residuals. Split and normalized conformal provide distribution-free, finite-sample marginal coverage guarantees under issuer-level exchangeability (`0.881` split, issuer-bootstrap 95% CI `[0.838, 0.919]`; `0.886` normalized, CI `[0.845, 0.923]` at nominal `0.90`).

## 2. Why predict spread as target instead of price?
Bond prices depend non-linearly on coupon, maturity, and the risk-free curve. Predicting credit spread in basis points isolates credit and liquidity risk, and continuous `curve + spread` discounting maps `[L, U]` spread intervals monotonically to `[price(U), price(L)]` with identical coverage.

## 3. Why issuer-disjoint splits instead of random bond-row splits?
Bonds from the same issuer share a latent issuer effect (`22.0` bps std). Random row splits leak issuer credit information across train, calibration, and test, overstating accuracy and coverage. `issuer_splits` partitions whole issuers (`240` train / `80` calibration / `80` test).

## 4. How do Normalized and Split conformal compare?
`SplitConformal` applies the `ceil((n+1)*(1-alpha))/n` correction for constant-width intervals (`79.74` bps, `0.881` coverage). `NormalizedConformal` scales intervals by a 5-fold GroupKFold OOF residual-scale model (`81.99` bps, `0.886` coverage), adapting width to bond-level heteroscedasticity.

## 5. What breaks under distribution shift, and why does Adaptive reach only 0.574?
Conformal's guarantee requires exchangeability. On `shifted` (`+65 + 1.5*maturity` bps jump + unseen sector, MAE `71.31` bps), static `split` drops to `0.112`. `AdaptiveConformal` (`lr=0.02`) widens intervals to `150.11` bps and reaches `0.574`, still far below `0.90` because bounded online `alpha` updates lag a large sustained shift.

## 6. What changes at 10x scale (~150,000 bonds)?
At 10x scale, bottlenecks are 5-fold GroupKFold OOF training, sequential `QuantileGBM` fits, and Python `itertuples` cashflow discounting. Fixes: vectorize NumPy cashflow discounting, subsample OOF rows for scale estimation, and parallelize LightGBM (`n_jobs`).

## 7. Why use synthetic truth parameterized by BSE equity/illiquidity stats?
Observed illiquid bond trades lack contemporaneous fair-value labels (`12%` missing, `20%` stale, `3%` outliers). Aggregate BSE equity/illiquidity stats (`data/derived/bse_illiquid_stats.json`, never raw rows) are used only for realism in a synthetic universe with measurable true spreads.

## 8. How does the QuantileGBM baseline compare?
On the 15k dataset at nominal `0.90`, `QuantileGBM` (`0.05`/`0.95`) is on par in coverage (`0.882`, `85.80` bps width, `112.88` IS) but has no finite-sample coverage guarantee (it dropped to `0.784` on the earlier 1k dataset).

## 9. How did you prevent calibration leakage in NormalizedConformal?
Fitting the scale model and scoring `residual / scale` on `calibration` caused severe overfitting (`0.700` coverage on the earlier small dataset). Training the scale model on issuer-grouped 5-fold OOF `train` residuals keeps `calibration` strictly out-of-sample (`0.886` coverage on 15k).

## 10. What does the Student-t (df=3) heavy-tail stress scenario show?
On `heavy_tail` (`df=3`, MAE `29.98` bps), `gaussian` (`0.880`, `117.86` bps), `split` (`0.868`, `111.89` bps), and `normalized` (`0.878`, `132.61` bps) are comparable; conformal's value is its distribution-free guarantee rather than assuming normality.

## 11. How do you guarantee price positivity and monotonicity?
`cashflows.py` validates positive maturity and non-negative coupon, prorates final stubs, and discounts strictly positive cashflows with `exp(-(r + spread) * t)`, ensuring price is finite, positive, and strictly decreasing in spread.

## 12. Why label peak memory as Python-traced only?
`tracemalloc` measures Python heap allocations (`1.546 MB`) and excludes C/C++ native allocations inside LightGBM (`lib_lightgbm.so`), so we label it explicitly to avoid under-reporting native memory.

## 13. How does `cli.py price` explain single-bond predictions?
It fits `SpreadGBM` and `SplitConformal`, outputs point price, confidence interval, spread, and `explain_top_drivers` using LightGBM SHAP contributions (`pred_contrib=True`) aggregated per feature.

## 14. How is concurrency and reproducibility handled?
Fitted `SpreadGBM`, `SplitConformal`, and `NormalizedConformal` objects are immutable after `fit()`, so batch scoring is thread-safe; `AdaptiveConformal` holds per-stream state (`alpha`) and is not shared across threads. Fixed seeds (`20261205`) and pinned Docker dependencies ensure identical non-timing outputs across runs.

## 15. How are unseen issuers, missing features, and zero-coupon bonds handled?
`issuer_id` is excluded from features; `SimpleImputer` handles `NaN`s; `OneHotEncoder(handle_unknown="ignore")` handles unseen sectors/ratings; `cashflows.py` prices `coupon=0.0` as a single principal cashflow at maturity.

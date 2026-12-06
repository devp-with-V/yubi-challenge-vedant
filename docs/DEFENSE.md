# Defense Notes (15 Questions)

## 1. Why conformal prediction over Gaussian intervals?
Gaussian intervals (`1.645 * std`) assume symmetric, homoscedastic normal residuals. Split and normalized conformal provide distribution-free, finite-sample coverage guarantees under exchangeability without normality assumptions (`0.881` split / `0.886` normalized at nominal `0.90` on 15k bonds, and `0.868` / `0.878` under Student-t `df=3` heavy tails).

## 2. Why predict spread as target instead of price?
Bond prices depend non-linearly on coupon, maturity, and the risk-free curve. Predicting credit spread in basis points isolates credit and liquidity risk, and continuous `curve + spread` discounting maps `[L, U]` spread intervals monotonically to `[price(U), price(L)]` with identical coverage.

## 3. Why issuer-disjoint splits instead of random bond-row splits?
Bonds from the same issuer share a latent issuer effect (`22.0` bps std). Random row splits leak issuer credit information across train, calibration, and test, overstating accuracy and coverage. `issuer_splits` partitions whole issuers (`240` train / `80` calibration / `80` test).

## 4. How do Normalized and Split conformal compare?
`SplitConformal` gives constant-width symmetric intervals (`79.74` bps, `0.881` coverage). `NormalizedConformal` scales intervals by a 5-fold GroupKFold OOF residual-scale model (`81.99` bps, `0.886` coverage), widening uncertain illiquid/long-maturity bonds while tightening liquid ones.

## 5. What breaks under distribution shift, and why does Adaptive reach only 0.574?
Conformal's finite-sample guarantee requires exchangeability. On `shifted` (`+65 + 1.5*maturity` bps jump + unseen sector, MAE `71.31` bps), static `split` drops to `0.112`. `AdaptiveConformal` (`lr=0.02`) widens intervals to `150.11` bps and recovers `0.574`, but bounded online `alpha` updates cannot instantly offset a large sustained regime jump.

## 6. What changes at 10x scale (~150,000 bonds)?
At 10x scale, bottlenecks are 5-fold GroupKFold OOF training, sequential `QuantileGBM` fits, and Python `itertuples` cashflow discounting. Fixes: vectorize NumPy cashflow discounting, cap/subsample OOF rows for scale estimation, and enable multi-threaded LightGBM (`n_jobs`).

## 7. Why use synthetic truth parameterized by BSE equity/illiquidity stats?
Observed illiquid bond trades lack contemporaneous fair-value labels (`12%` missing, `20%` stale, `3%` outliers). Aggregate BSE stats (`data/derived/bse_illiquid_stats.json`, never raw rows) calibrate realistic staleness/liquidity rates in a synthetic universe where true spread and price are measurable.

## 8. Why does the QuantileGBM baseline under-cover nominal 0.90?
`QuantileGBM` (`0.05`/`0.95`) fits conditional quantiles on training data without held-out residual calibration, yielding `0.882` coverage (`112.88` IS) on 15k bonds and `0.784` on 1k bonds because unseen-issuer tail residuals exceed training quantiles.

## 9. How did you prevent calibration leakage in NormalizedConformal?
Fitting the scale model and scoring `residual / scale` on `calibration` caused severe overfitting (`0.700` coverage). We train the scale model on issuer-grouped 5-fold OOF `train` residuals so `calibration` remains strictly out-of-sample (`0.886` coverage).

## 10. Why add a Student-t (df=3) heavy-tail stress scenario?
Financial spread shocks are fat-tailed. Under `heavy_tail` (`df=3`, MAE `29.98` bps), `SplitConformal` stays within issuer-cluster binomial tolerance (`0.868` coverage, `111.89` bps width) without any hyperparameter tuning.

## 11. How do you guarantee price positivity and monotonicity?
`cashflows.py` validates positive maturity and non-negative coupon, prorates final stubs, and discounts strictly positive cashflows with `exp(-(r + spread) * t)`, ensuring price is finite, positive, and strictly decreasing in spread.

## 12. Why label peak memory as Python-traced only?
`tracemalloc` measures Python heap allocations (`1.650 MB`) and excludes C/C++ native allocations inside LightGBM (`lib_lightgbm.so`), so we state this explicitly to avoid under-reporting native memory.

## 13. How does `cli.py price` explain single-bond predictions?
It fits `SpreadGBM` and `SplitConformal`, outputs point price, confidence interval, spread, and `explain_top_drivers` using LightGBM SHAP contributions (`pred_contrib=True`) aggregated per feature (e.g., `rating`, `seniority`, `maturity_years`).

## 14. How is reproducibility enforced across runs and environments?
Fixed seeds (`20261205`), config-driven generation, pinned `requirements.txt` and `python:3.11.10-slim-bookworm` Dockerfile, and verified identical non-timing outputs across consecutive `docker run --rm yubi-p2` runs.

## 15. How are unseen issuers, missing features, and zero-coupon bonds handled?
`issuer_id` is excluded from model features; `SimpleImputer` handles `NaN`s; `OneHotEncoder(handle_unknown="ignore")` handles unseen sectors/ratings; `cashflows.py` prices `coupon=0.0` as a single principal cashflow at maturity.

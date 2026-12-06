# Defense Notes

## 1. Why predict spreads and map to prices instead of predicting prices directly?
Bond prices depend non-linearly on coupon, maturity, and the risk-free curve. Predicting credit spread in basis points isolates issuer and liquidity risk, and discounting dated cashflows with `curve + spread` guarantees price positivity, finiteness, and strict monotonicity in spread. Thus, a calibrated `[lower_spread, upper_spread]` interval maps directly to `[price(upper_spread), price(lower_spread)]` with identical finite-sample coverage (`0.881` for split, `0.886` for normalized at nominal `0.90`).

## 2. Why split by issuer instead of by bond?
Bonds from the same issuer share latent credit effects. Splitting individual bond rows leaks issuer effects across train, calibration, and test, artificially shrinking residuals and overstating held-out coverage. `issuer_splits` partitions whole issuers (`240` train / `80` calibration / `80` test issuers across `15,019` bonds) so every held-out evaluation tests unseen issuers.

## 3. How does Conformal compare to Quantile Regression and Gaussian intervals?
In the `15,019`-bond Docker run at nominal `0.90`, `SplitConformal` achieves `0.881` coverage with the tightest mean width (`79.74` bps) and lower interval score (`106.16`) than `QuantileGBM` (`0.882` coverage, `85.80` bps width, `112.88` interval score). `NormalizedConformal` achieves `0.886` coverage (`81.99` bps width) while adapting interval width to bond-level heteroscedasticity across liquidity and maturity buckets.

## 4. What happens under distribution shift, and what does Adaptive Conformal do?
Under a regime shift (`shifted` test set, spread MAE rises from `20.30` to `71.31` bps), exchangeability breaks and static `split` coverage drops from `0.881` to `0.112`. `AdaptiveConformal` updates `alpha` online via rolling error feedback, widening mean interval width from `79.74` to `150.11` bps and lifting shifted coverage to `0.574` (cutting interval score from `735.29` to `297.03`). It is explicitly a shift monitor, not a static exchangeability guarantee.

## 5. How did you prevent calibration leakage in Normalized Conformal?
Fitting the residual-scale model on `calibration` and scoring `residual / scale` in-sample caused severe overfitting (`0.700` coverage). We fixed this by training the scale model on issuer-grouped 5-fold out-of-fold residuals from `train` only, keeping `calibration` strictly out-of-sample (`0.886` coverage).

## 6. Why synthetic truth instead of training on raw BSE trade prices?
Observed illiquid bond trades are sparse, stale (`20%`), missing (`12%`), or noisy (`3%` outliers) without contemporaneous fair-value labels. We derive only aggregate illiquidity statistics (`data/derived/bse_illiquid_stats.json`, never raw rows) to parameterize a deterministic synthetic universe where true spread and price are known.

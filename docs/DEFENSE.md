# Defense Notes

## 1. Why predict spreads and map to prices instead of predicting prices directly?
Bond prices depend non-linearly on coupon, maturity, and the risk-free curve. Predicting credit spread in basis points isolates issuer and liquidity risk, and discounting dated cashflows with `curve + spread` guarantees price positivity, finiteness, and strict monotonicity in spread. Thus, a calibrated `[lower_spread, upper_spread]` interval maps directly to `[price(upper_spread), price(lower_spread)]` with identical finite-sample coverage (`0.925` for split, `0.930` for normalized at nominal `0.90`).

## 2. Why split by issuer instead of by bond?
Bonds from the same issuer share latent credit effects. Splitting individual bond rows leaks issuer effects across train, calibration, and test, artificially shrinking residuals and overstating held-out coverage. `issuer_splits` partitions whole issuers (`108` train / `36` calibration / `36` test issuers) so every held-out evaluation tests unseen issuers.

## 3. Why did quantile regression undercover (`0.784` at nominal `0.90`)?
Independent `QuantileGBM` models fit conditional `0.05` and `0.95` quantiles on training data without finite-sample calibration on held-out residuals. On unseen issuers, residual tails are wider than in-sample training quantiles, leaving `0.784` empirical coverage vs `0.925` (split) and `0.930` (normalized).

## 4. What happens under distribution shift, and what does Adaptive Conformal do?
Under a regime shift (`shifted` test set, spread MAE rises from `24.23` to `76.64` bps), exchangeability breaks and static `split` coverage drops from `0.925` to `0.261`. `AdaptiveConformal` updates `alpha` online via rolling error feedback, widening mean interval width from `106.60` to `181.22` bps and lifting shifted coverage to `0.654` (halving interval score from `651.81` to `328.40`). It is explicitly a shift monitor, not a static exchangeability guarantee.

## 5. How did you prevent calibration leakage in Normalized Conformal?
Fitting the residual-scale model on `calibration` and scoring `residual / scale` in-sample caused severe overfitting (`0.700` coverage). We fixed this by training the scale model on issuer-grouped 5-fold out-of-fold residuals from `train` only, keeping `calibration` strictly out-of-sample (`0.930` coverage).

## 6. Why synthetic truth instead of training on raw BSE trade prices?
Observed illiquid bond trades are sparse, stale (`20%`), missing (`12%`), or noisy (`3%` outliers) without contemporaneous fair-value labels. We derive only aggregate illiquidity statistics (`data/derived/bse_illiquid_stats.json`, never raw rows) to parameterize a deterministic synthetic universe where true spread and price are known.

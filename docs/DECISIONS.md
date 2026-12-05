# Decisions

## 2026-12-05 — Synthetic truth is the calibration core
**Context:** observed illiquid trades lack verified contemporaneous bond fair values. **Decision:** generate bond-level spread and price truth, optionally parameterized by aggregated BSE illiquidity statistics. **Alternatives:** train on BSE prices or require CCIL access. **Rationale:** enables measurable coverage without leakage, network, or incompatible equity labels.

## 2026-12-05 — Split by issuer
**Context:** several bonds share an issuer effect. **Decision:** partition whole issuers before model fitting. **Alternatives:** random bond-row splitting. **Rationale:** row splits leak issuer credit information and overstate held-out calibration.

## 2026-12-05 — Continuous spread discounting and prorated stubs
**Context:** spread must map monotonically to price for interval coverage preservation. **Decision:** discount every dated cashflow with curve plus continuous spread and pro-rate the final coupon stub. **Alternatives:** yield-to-maturity approximation or rounded coupon dates. **Rationale:** direct monotonicity and correct non-integral maturities.

## 2026-12-05 — Calibrate after fitting
**Context:** model residuals are heteroscedastic and may be non-Gaussian. **Decision:** reserve issuer-disjoint calibration rows for split/normalized conformal scores. **Alternatives:** Gaussian residual assumptions. **Rationale:** finite-sample marginal coverage under exchangeability; adaptive feedback is explicitly only a shift monitor, not a coverage guarantee.


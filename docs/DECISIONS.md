# Decisions

## 2026-12-05 — Synthetic truth is the calibration core
**Context:** observed illiquid trades lack verified contemporaneous bond fair values. **Decision:** generate bond-level spread and price truth, optionally parameterized by aggregated BSE illiquidity statistics. **Alternatives:** train on BSE prices or require CCIL access. **Rationale:** enables measurable coverage without leakage, network, or incompatible equity labels.

## 2026-12-05 — Split by issuer
**Context:** several bonds share an issuer effect. **Decision:** partition whole issuers before model fitting. **Alternatives:** random bond-row splitting. **Rationale:** row splits leak issuer credit information and overstate held-out calibration.


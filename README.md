# Yubi Engineering Campus Challenge — Problem 2

Deterministic illiquid fixed-income valuation engine with issuer-disjoint conformal intervals, monotonic cashflow pricing, and single-bond SHAP-driver CLI (`15,019` bonds across `400` issuers; Docker runtime `25.61s`; `27/27` tests passing).

```text
config -> synthetic universe -> issuer split -> models -> conformal calibration -> evaluation
                    ^
          optional BSE summary statistics (never raw data)
```

Run the full pipeline with one command:

```bash
make run
```

Pinned container execution and full test suite (including Hypothesis property tests):

```bash
make docker-run
make docker-test
```

Single-bond pricing with interval and top drivers:

```bash
python -m yubi_p2.cli price --coupon 0.08 --maturity-years 6.5 --rating BBB --sector industrials --coverage 0.90
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for design, [docs/DEFENSE.md](docs/DEFENSE.md) for Q&A, and [SUBMISSION.md](SUBMISSION.md) for the full benchmark summary.

# Yubi Engineering Campus Challenge — Problem 2

Inference engine for illiquid fixed-income spreads, prices, and calibrated intervals.

```text
config -> synthetic universe -> issuer split -> models -> conformal calibration -> evaluation
                    ^
          optional BSE summary statistics (never raw data)
```

Run the full pipeline with one command:

```bash
make run
```

See `docs/ARCHITECTURE.md` for design, assumptions, and extension points.


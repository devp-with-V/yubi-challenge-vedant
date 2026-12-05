# Handoff

## Current state
Phase 5 metric primitives are implemented but not yet committed. The exact next step is to integrate them into `cli.py`: fit only on train, calibrate only on calibration, evaluate only test/shifted-test, write `results/metrics.md` and reliability plot, then expose `bench`. Keep calibration rows out of every reported test metric.

## Verify
`PYTHONPATH=src python -m pytest tests/unit/test_metrics.py -q` (currently 2 passed); `PYTHONPATH=src python -m pytest -q`; `PYTHONPATH=src python -m yubi_p2.cli run --config config/default.yaml`.

## Known issues/open questions
The raw BSE CSV is supplied locally and intentionally ignored; run `make data` to produce aggregate stats. Requirements are pinned but not installed into the current Python environment, so Ruff is absent. `make run` needs `PYTHONPATH=src` in this pre-install environment; packaging configuration will remove this later.

## Files touched
Phase 0–4 files plus `src/yubi_p2/eval/{metrics,benchmark}.py`, `tests/unit/test_metrics.py`, and Phase 5 partial-progress context updates.


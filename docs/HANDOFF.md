# Handoff

## Current state
Phases 0–3 are implemented and verified. The exact next step is Phase 4: implement split and normalized conformal residual calibration on calibration rows, then map spread bounds to price bounds with the pricing primitive. Keep all fitting scoped to training rows and all residual quantiles scoped to calibration rows. The Phase 3 changes are awaiting the next approved conventional commit.

## Verify
`python scripts/derive_real_stats.py --config config/default.yaml`; `$env:PYTHONPATH='src'; python -m pytest -q` (currently 13 passed); `$env:PYTHONPATH='src'; python -m yubi_p2.cli run --config config/default.yaml`.

## Known issues/open questions
The raw BSE CSV is supplied locally and intentionally ignored; run `make data` to produce aggregate stats. Requirements are pinned but not installed into the current Python environment, so Ruff is absent. `make run` needs `PYTHONPATH=src` in this pre-install environment; packaging configuration will remove this later.

## Files touched
Phase 0–2 files plus `src/yubi_p2/models/{baseline,gbm}.py`, `tests/unit/test_models.py`, `config/default.yaml`, CLI point-model results, and Phase 3 context updates.


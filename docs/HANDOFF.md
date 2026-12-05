# Handoff

## Current state
Phases 0–4 are implemented and verified. The exact next step is Phase 5: add evaluation metrics (coverage/width/interval score/pinball/MAE-RMSE), price-bound mapping, breakdowns, Markdown report, plots, and latency/memory benchmark. Keep the calibration set distinct from test results. The Phase 4 changes are awaiting the next approved conventional commit.

## Verify
`python scripts/derive_real_stats.py --config config/default.yaml`; `$env:PYTHONPATH='src'; python -m pytest -q` (currently 15 passed); `$env:PYTHONPATH='src'; python -m yubi_p2.cli run --config config/default.yaml`.

## Known issues/open questions
The raw BSE CSV is supplied locally and intentionally ignored; run `make data` to produce aggregate stats. Requirements are pinned but not installed into the current Python environment, so Ruff is absent. `make run` needs `PYTHONPATH=src` in this pre-install environment; packaging configuration will remove this later.

## Files touched
Phase 0–3 files plus `src/yubi_p2/conformal/{split,normalized,adaptive}.py`, `tests/invariants/test_conformal.py`, conformal config, and Phase 4 context updates.


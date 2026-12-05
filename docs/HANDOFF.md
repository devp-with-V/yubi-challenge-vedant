# Handoff

## Current state
Phases 0 and 1 are implemented and verified. The next exact step is to begin Phase 2 by extending cashflow/curve tests (zero coupon, finite/positive prices, extreme maturities) before adding model code. Synthetic data and the temporary `make run` summary CLI are ready. The working tree has not yet been committed because Git index access requires user approval.

## Verify
`python scripts/derive_real_stats.py --config config/default.yaml`; `$env:PYTHONPATH='src'; python -m pytest -q` (currently 5 passed); `$env:PYTHONPATH='src'; python -m yubi_p2.cli run --config config/default.yaml`.

## Known issues/open questions
The raw BSE CSV is supplied locally and intentionally ignored; run `make data` to produce aggregate stats. Requirements are pinned but not installed into the current Python environment, so Ruff is absent. `make run` needs `PYTHONPATH=src` in this pre-install environment; packaging configuration will remove this later.

## Files touched
Phase 0 files plus `src/yubi_p2/{config,data,pricing,cli}.py`, `scripts/derive_real_stats.py`, `tests/unit/test_data.py`, and derived-stat workflow.


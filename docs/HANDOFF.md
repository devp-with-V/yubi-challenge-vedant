# Handoff

## Current state
Phases 0–2 are implemented and Phase 2 is verified. The exact next step is Phase 3: add a comparables baseline, then a LightGBM spread model using explicit preprocessing for missing/categorical features. Keep issuer-disjoint splits and use only training rows to fit encoders/models. The Phase 2 changes are awaiting the next approved conventional commit.

## Verify
`python scripts/derive_real_stats.py --config config/default.yaml`; `$env:PYTHONPATH='src'; python -m pytest -q` (currently 11 passed); `$env:PYTHONPATH='src'; python -m yubi_p2.cli run --config config/default.yaml`.

## Known issues/open questions
The raw BSE CSV is supplied locally and intentionally ignored; run `make data` to produce aggregate stats. Requirements are pinned but not installed into the current Python environment, so Ruff is absent. `make run` needs `PYTHONPATH=src` in this pre-install environment; packaging configuration will remove this later.

## Files touched
Phase 0–1 files plus `src/yubi_p2/pricing/cashflows.py`, `src/yubi_p2/data/generator.py`, `tests/invariants/test_pricing.py`, and context updates for Phase 2.


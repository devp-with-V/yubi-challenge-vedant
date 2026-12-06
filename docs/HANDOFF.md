# Handoff

## Current state
Feature-complete and frozen at tag `freeze`. Includes 15,019-bond / 400-issuer universe, `shifted` and `heavy_tail` (Student-t df=3) stress scenarios, `cli.py price` single-bond pricing with top drivers, and Python-traced-only peak memory labeling.

## Verify
`docker build -t yubi-p2 . && docker run --rm -v "${PWD}/results:/app/results" yubi-p2` (25.61s); `docker run --rm yubi-p2 python -m pytest -q` (27 passed); `docker run --rm yubi-p2 python -m yubi_p2.cli price --coupon 0.08 --maturity-years 6.5 --rating BBB --sector industrials --coverage 0.90`.

## Known issues/open questions
None.

## Files touched
`config/default.yaml`, `src/yubi_p2/data/generator.py`, `src/yubi_p2/models/gbm.py`, `src/yubi_p2/cli.py`, `tests/invariants/test_phase6_invariants.py`, `tests/unit/test_cli_price.py`, `SUBMISSION.md`, `docs/{PROGRESS,HANDOFF}.md`, `results/{metrics.md,reliability.png}`.

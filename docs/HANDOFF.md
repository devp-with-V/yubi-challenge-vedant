# Handoff

## Current state
Feature-complete and frozen at tag `freeze`. Synthetic universe scaled to 15,019 bonds across 400 issuers (`9026` train / `2996` calibration / `2997` test). Docker build and two consecutive Docker runs succeeded in 21.56s with identical non-timing output, and `results/metrics.md` matches the Docker output.

## Verify
`docker build -t yubi-p2 . && docker run --rm -v "${PWD}/results:/app/results" yubi-p2` (21.56s); `docker run --rm yubi-p2 python -m pytest -q` (25 passed); `docker run --rm yubi-p2 python -m ruff check src tests scripts`.

## Known issues/open questions
None.

## Files touched
`config/default.yaml`, `Dockerfile`, `tests/invariants/test_phase6_invariants.py`, `SUBMISSION.md`, `docs/{DEFENSE,TASKS,DECISIONS,PROGRESS,HANDOFF}.md`, `results/{metrics.md,reliability.png}`.

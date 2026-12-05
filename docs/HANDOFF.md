# Handoff

## Current state
Phase 5 is complete: `cli.py run` writes `results/metrics.md` and `results/reliability.png`, and `cli.py bench` reports p50/p95/p99 latency, single/batch throughput, and peak memory. Held-out 90% coverage is 0.925 (split) and 0.930 (normalized). Next step: Phase 7a/b — add `pyproject.toml` packaging to remove `PYTHONPATH=src` and verify `Dockerfile` build/run end-to-end.

## Verify
`PYTHONPATH=src python -m pytest -q` (17 passed); `PYTHONPATH=src python -m yubi_p2.cli run --config config/default.yaml`; `PYTHONPATH=src python -m yubi_p2.cli bench --config config/default.yaml`.

## Known issues/open questions
`make run` still uses `PYTHONPATH=src` until `pyproject.toml` editable install is added; `Dockerfile` build/run has not been verified yet.

## Files touched
`src/yubi_p2/cli.py`, `src/yubi_p2/conformal/normalized.py`, `src/yubi_p2/eval/benchmark.py`, `src/yubi_p2/models/{__init__.py,quantile.py}`, `results/{metrics.md,reliability.png}`, `docs/{TASKS,PROGRESS,HANDOFF,AI_AUDIT_LOG}.md`.

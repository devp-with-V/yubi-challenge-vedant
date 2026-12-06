# Handoff

## Current state
Feature-complete and frozen at tag `freeze`. Includes issuer-cluster bootstrap 95% CIs (`[0.838, 0.919]` split, `[0.845, 0.923]` normalized), `SUBMISSION.md` (684 words <= 720, exact required schema), and `docs/DEFENSE.md`.

## Verify
`make docker-run` (about 25s); `make docker-test` (28 passed, 0 skipped, 0 failed); `docker run --rm yubi-p2 python -m ruff check src tests scripts`.

## Known issues/open questions
Fill `<COMMIT_HASH>` in `SUBMISSION.md` with the final commit SHA if submitting as a static snapshot.

## Files touched
`src/yubi_p2/eval/metrics.py`, `src/yubi_p2/cli.py`, `tests/unit/{test_metrics.py,test_submission.py}`, `SUBMISSION.md`, `docs/{DEFENSE,PROGRESS,HANDOFF}.md`, `results/{metrics.md,reliability.png}`.

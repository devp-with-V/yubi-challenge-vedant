# Agent Entry Point

## Goal and deadline
Build the Problem 2 illiquid fixed-income valuation engine with rigorously calibrated intervals. Hard cutoff: **Sunday 6 Dec 2026, 5:00 PM IST**; feature-complete by 2 PM and freeze by 4 PM.

## Start protocol
Read this file, `docs/HANDOFF.md`, `docs/TASKS.md`, then the final 30 lines of `docs/PROGRESS.md`. Do not reread unchanged files.

## Commands
`make run` executes the deterministic pipeline; `make test`, `make lint`, `make bench`, and `make data` validate focused work. Set `PYTHONPATH=src` if invoking modules directly.

## Map
`src/yubi_p2/data` handles sources, generation, and issuer splits; `pricing` prices curve/cashflows; `models` predicts spreads; `conformal` calibrates uncertainty; `eval` writes reports. Tunables live in `config/default.yaml`; tests mirror requirements under `tests/`.

## Rules
- Fixed seeds and config-driven behavior; no runtime network calls or hardcoded outputs.
- Type hints, docstrings for public functions, small deterministic modules.
- Keep raw data private: `data/raw/` is ignored. Commit summary statistics only.
- Train/calibration/test issuers must be disjoint.
- Every completed task gets one conventional commit plus same-commit updates to TASKS, PROGRESS, HANDOFF, and applicable DECISIONS/AI audit log.
- Before stopping, rewrite HANDOFF with state, exact next step, verification, bugs/questions, and touched files.
- Keep context docs compact; never commit secrets.

## References
`docs/PRD.md`, `ARCHITECTURE.md`, `DATA_SPEC.md`, `INVARIANTS.md`, `DECISIONS.md`, `TASKS.md`, `PROGRESS.md`, `HANDOFF.md`, and `AI_AUDIT_LOG.md` are the project memory.


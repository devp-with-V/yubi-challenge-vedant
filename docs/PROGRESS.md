# Progress

2026-12-05 00:00 IST — Phase 0 scaffolded: deterministic dependency pins, Make targets, Docker/CI, context contract, and placeholder test layout. Rationale: give later agents a safe resumption point. Smoke test passed; Ruff awaits installation from pinned requirements.

2026-12-05 00:15 IST — Phase 1 implemented: deterministic issuer-level synthetic universe, Nelson–Siegel cashflow truth, noisy/stale/missing observations, source schema, issuer-disjoint splits, and a BSE aggregate-only derivation script. Why: establishes known labels for coverage validation without raw-data leakage. Verification: 5 tests passed; CLI generated 989 bonds across disjoint issuer partitions.

2026-12-05 00:25 IST — Phase 2 completed: added dated cashflow schedules with prorated stubs, continuous curve-plus-spread discounting, and duration calculation used by the generator. Why: preserves price/spread monotonicity required for mapping calibrated intervals. Verification: 11 tests passed and CLI run succeeded.

2026-12-05 00:35 IST — Phase 3 completed: added issuer-safe comparables matrix baseline and deterministic LightGBM spread model (with sklearn portability fallback), feature preprocessing, and pipeline comparison output. Why: establish point-estimation baselines before uncertainty calibration. Verification: 13 tests passed (one non-failing joblib CPU-discovery warning).

2026-12-05 00:45 IST — Phase 4 completed: added finite-sample split conformal, residual-scale normalized conformal, and bounded rolling-alpha adaptive conformal primitives. Why: produce model-agnostic intervals while documenting exchangeability limits. Verification: 15 tests passed (same non-failing joblib CPU-discovery warning).

2026-12-06 00:10 IST — Phase 5 metric primitives completed: held-out coverage, width, interval score, pinball, MAE/RMSE, monotonic price-bound mapping, group breakouts, and benchmark timing/memory helper added. Verification: known-value metric tests passed; pipeline/report integration remains next.


2026-12-06 01:31 IST — Phase 5 completed: integrated split, normalized (with GroupKFold OOF train scale residuals to eliminate in-sample calibration leakage), quantile, Gaussian, and adaptive conformal evaluation into `cli.py`; generated `results/metrics.md` and `results/reliability.png`; added single-row throughput to `benchmark.py`. Verification: 17 tests passed; `test/split` coverage 0.925 and `test/normalized` coverage 0.930 at nominal 0.90; runtime 6.21s.

2026-12-06 01:36 IST — Packaging & Phase 6 completed: added `pyproject.toml` (with `pythonpath = ["src"]` for pytest), `.dockerignore`, updated `Dockerfile` (`libgomp1`, `make`, pinned deps, `--no-deps .`), and added `tests/invariants/test_phase6_invariants.py` (interval containment, nesting, binomial coverage tolerance, issuer disjointness, determinism, edge cases, and Hypothesis price monotonicity). Verification: 23 passed, 1 skipped (Hypothesis absent locally); two CLI runs identical apart from timing/memory lines (runtime ~5.0–5.4s). Docker daemon not running on host (`dockerDesktopLinuxEngine` pipe unavailable).

2026-12-06 01:37 IST — Phase 8 & 9 completed: added `docs/DEFENSE.md`, `SUBMISSION.md` (585 words <= 800, grounded in `results/metrics.md` and `docs/AI_AUDIT_LOG.md`), and `tests/unit/test_submission.py`. Verification: 24 passed, 1 skipped (Hypothesis absent locally). Ready to commit and tag `freeze`.

2026-12-06 10:52 IST — Scaled `config/default.yaml` to 400 issuers / 15,019 bonds (`9026` train / `2996` cal / `2997` test), verified `docker build -t yubi-p2 .` and two `docker run --rm yubi-p2` runs (21.56s, identical non-timing output), updated `Dockerfile` and `test_phase6_invariants.py` (cluster-level issuer count for binomial tolerance), and synced `results/metrics.md`, `SUBMISSION.md`, and `docs/DEFENSE.md` to Docker output.

2026-12-06 10:56 IST — Added Student-t(df=3) `heavy_tail` stress scenario (`config/default.yaml`, `generator.py`, `cli.py`), labeled benchmark peak memory as Python-traced only (excluding LightGBM native memory), and added `cli.py price` command with SHAP/importance top drivers and unit/binomial tests. Verified inside Docker: 25.61s end-to-end `run`, `price` CLI JSON output, and `27 passed` in `pytest`.

2026-12-06 10:58 IST — Added `docker-run` and `docker-test` targets to `Makefile` and `README.md`, updated `.github/workflows/ci.yml` to install editable package and run `make lint`, `make test`, and `make run`, and fixed Ruff E702 in `tests/unit/test_metrics.py`. Verified inside pinned Docker container: `ruff check` passed (`All checks passed!`) and `pytest -q -rs` passed **27 passed, 0 skipped, 0 failed** in `7.06s` (including Hypothesis).

2026-12-06 11:13 IST — Added `issuer_bootstrap_ci` to `eval/metrics.py` and `cli.py` (`test/split` 95% CI `[0.838, 0.919]`, `test/normalized` 95% CI `[0.845, 0.923]` at nominal 0.90), enforced `<= 720` words in `test_submission.py`, and rewrote `SUBMISSION.md` (684 words) and `docs/DEFENSE.md` to exact template and Docker source-of-truth numbers.

# AI Assistance Audit Log

| Date | Tool | Finding | Diagnosis / fix |
|---|---|---|---|
| 2026-12-05 | Codex | `Protocol` was imported from `collections.abc`, causing test collection to fail on Python 3.12. | Corrected import to `typing.Protocol`; reran data tests and CLI. |

| 2026-12-06 | Codex | `NormalizedConformal.fit` fit `scale_model` on `calibration_frame` and scored `self.scores = residual / scale` in-sample on the same rows, causing 0.700 held-out coverage. | Trained `scale_model` on issuer-grouped out-of-fold train residuals (with half-split fallback); held-out coverage recovered to 0.930. |
| 2026-12-06 | Codex | Uncommitted `cli.py` omitted `adaptive.update(...)` on shifted rows and plotted a single point on `reliability.png`. | Wired `adaptive.update` in shifted loop and evaluated `[0.80, 0.90, 0.95]` nominal levels for reliability plot. |

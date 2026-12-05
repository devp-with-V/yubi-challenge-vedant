# AI Assistance Audit Log

| Date | Tool | Finding | Diagnosis / fix |
|---|---|---|---|
| 2026-12-05 | Codex | `Protocol` was imported from `collections.abc`, causing test collection to fail on Python 3.12. | Corrected import to `typing.Protocol`; reran data tests and CLI. |


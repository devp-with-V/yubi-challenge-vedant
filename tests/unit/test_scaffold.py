"""Basic scaffold contract."""

from pathlib import Path


def test_required_project_files_exist() -> None:
    root = Path(__file__).parents[2]
    for name in ("AGENTS.md", "README.md", "requirements.txt", "config/default.yaml"):
        assert (root / name).is_file()

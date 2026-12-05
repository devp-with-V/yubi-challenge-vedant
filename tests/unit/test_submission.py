"""Verify SUBMISSION.md adheres to the 800-word limit and required disclosures."""

from pathlib import Path


def test_submission_word_count_and_sections() -> None:
    text = Path(__file__).parents[2].joinpath("SUBMISSION.md").read_text(encoding="utf-8")
    words = text.split()
    assert len(words) <= 800, f"SUBMISSION.md has {len(words)} words (limit 800)"
    for required in ("Codex", "Antigravity", "Claude", "AI_AUDIT_LOG.md"):
        assert required in text

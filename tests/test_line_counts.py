"""Tests for the per-file line count guard."""

from __future__ import annotations

from pathlib import Path

from scripts.check_line_counts import check_paths


def test_repo_passes_line_count_check() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assert check_paths([repo_root], base=repo_root) == 0


def test_line_count_check_fails_at_1000(tmp_path: Path) -> None:
    big = tmp_path / "too_big.py"
    big.write_text("x = 1\n" * 1000, encoding="utf-8")
    assert check_paths([big]) == 1

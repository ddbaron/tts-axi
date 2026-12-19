#!/usr/bin/env python3
"""Check per-file line counts across the repository.

Warns for any file strictly above 500 lines; fails (exit 1) for any file at
1000 lines or more.
"""

from __future__ import annotations

import sys
from pathlib import Path

WARN_THRESHOLD = 500
ERROR_THRESHOLD = 1000

_SKIP_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "build",
        "dist",
    }
)
_CHECKED_SUFFIXES = frozenset({".py", ".md", ".yml", ".yaml", ".toml", ".sh", ".txt"})


def _iter_files(roots: list[Path]) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            files.append(root)
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            relative_parts = path.relative_to(root).parts
            if any(part in _SKIP_DIRS or part.endswith(".egg-info") for part in relative_parts):
                continue
            if path.suffix in _CHECKED_SUFFIXES:
                files.append(path)
    return files


def check_paths(roots: list[Path], base: Path | None = None) -> int:
    warnings: list[tuple[str, int]] = []
    errors: list[tuple[str, int]] = []
    files = _iter_files(roots)

    for path in files:
        try:
            line_count = len(path.read_text(encoding="utf-8").splitlines())
        except UnicodeDecodeError:
            continue
        label = str(path.relative_to(base)) if base and path.is_relative_to(base) else str(path)
        if line_count >= ERROR_THRESHOLD:
            errors.append((label, line_count))
        elif line_count > WARN_THRESHOLD:
            warnings.append((label, line_count))

    for label, count in warnings:
        print(
            f"WARNING: {label} has {count} lines (exceeds {WARN_THRESHOLD})",
            file=sys.stderr,
        )
    for label, count in errors:
        print(
            f"ERROR: {label} has {count} lines (limit is {ERROR_THRESHOLD})",
            file=sys.stderr,
        )

    print(f"Checked {len(files)} files: {len(warnings)} warning(s), {len(errors)} error(s).")
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    repo_root = Path(__file__).resolve().parent.parent
    roots = [Path(arg) for arg in args] if args else [repo_root]
    return check_paths(roots, base=repo_root if not args else None)


if __name__ == "__main__":
    raise SystemExit(main())

"""Fast-path entry point for tts-axi.

Answers bare ``--version``, ``-v``, and ``-V`` without importing toon_format
or the command graph.
"""

from __future__ import annotations

import sys

from ._version import VERSION

_VERSION_FLAGS = ("--version", "-v", "-V")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 1 and args[0] in _VERSION_FLAGS:
        sys.stdout.write(VERSION + "\n")
        sys.stdout.flush()
        return 0
    from .cli import main as cli_main

    return cli_main(args)

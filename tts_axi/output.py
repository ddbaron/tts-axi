"""Shared TOON output boundary with universal secret redaction."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from typing import BinaryIO

import toon_format

from .contracts import CliError

REDACTED = "[REDACTED]"


def _redact_text(text: str, secrets: tuple[str, ...]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, REDACTED)
    return text


def _sanitize_text(text: str) -> str:
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def redact(value: object, secrets: tuple[str, ...]) -> object:
    """Replace every non-empty secret occurrence in strings and mapping keys."""
    if isinstance(value, str):
        return _sanitize_text(_redact_text(value, secrets))
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    if isinstance(value, tuple):
        return [redact(item, secrets) for item in value]
    if isinstance(value, dict):
        return {
            (_sanitize_text(_redact_text(key, secrets)) if isinstance(key, str) else key): redact(
                item, secrets
            )
            for key, item in value.items()
        }
    return value


def encode_document(document: Mapping[str, object], secrets: tuple[str, ...] = ()) -> bytes:
    """Encode one JSON-shaped document as redacted TOON plus a trailing newline."""
    redacted = redact(dict(document), secrets)
    assert isinstance(redacted, dict)
    text = toon_format.encode(redacted)
    return (text + "\n").encode("utf-8", "backslashreplace")


def error_document(error: CliError) -> dict[str, object]:
    """Structured error document with a message and corrective next steps."""
    return {"error": error.message, "help": [error.help_line]}


def write_document(
    document: Mapping[str, object],
    stream: BinaryIO | None = None,
    secrets: tuple[str, ...] = (),
) -> None:
    target = sys.stdout.buffer if stream is None else stream
    target.write(encode_document(document, secrets))
    target.flush()

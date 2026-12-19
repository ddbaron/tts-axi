"""Cross-module contracts and constants for tts-axi. Standard library only."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path

PROG = "tts-axi"
DIST_NAME = "tts-axi"

ENDPOINT_ENV = "TTS_AXI_ENDPOINT"
VOICE_ENV = "TTS_AXI_VOICE"
MODEL_ENV = "TTS_AXI_MODEL"
API_KEY_ENV = "TTS_AXI_API_KEY"
OPENAI_API_KEY_ENV = "OPENAI_API_KEY"
CONFIG_PATH_ENV = "TTS_AXI_CONFIG"
PLAYER_ENV = "TTS_AXI_PLAYER"
MIC_COURTESY_ENV = "TTS_AXI_MIC_COURTESY"
MIC_QUIET_GAP_ENV = "TTS_AXI_MIC_QUIET_GAP"

DEFAULT_MODEL = "tts-1"
DEFAULT_VOICE = "alloy"
DEFAULT_FORMAT = "pcm"
DEFAULT_FILE_FORMAT = "mp3"
DEFAULT_SAMPLE_RATE = 24000
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_MIC_COURTESY = True
DEFAULT_MIC_QUIET_GAP = 1.5
MIC_POLL_INTERVAL_SECONDS = 0.05
DOCTOR_TIMEOUT_SECONDS = 5.0
MAX_CONFIG_BYTES = 65536
MAX_ERROR_BODY_BYTES = 4096

VALID_FORMATS = ("pcm", "wav", "mp3", "opus", "flac", "aac")
VALID_PLAYERS = ("auto", "coreaudio", "ffplay", "sox", "pw-play", "paplay", "aplay", "afplay")
EXTENSION_TO_FORMAT: dict[str, str] = {
    ".pcm": "pcm",
    ".raw": "pcm",
    ".wav": "wav",
    ".mp3": "mp3",
    ".opus": "opus",
    ".ogg": "opus",
    ".flac": "flac",
    ".aac": "aac",
    ".m4a": "aac",
}

MIN_SPEED = 0.25
MAX_SPEED = 4.0
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 192000


class ExitCode(IntEnum):
    OK = 0
    FAILURE = 1
    USAGE = 2


class CliError(Exception):
    """A translated, user-facing failure. Never carries raw secrets."""

    def __init__(self, exit_code: ExitCode, message: str, help_line: str) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.message = message
        self.help_line = help_line


def usage_error(message: str, help_line: str) -> CliError:
    return CliError(ExitCode.USAGE, message, help_line)


def failure(message: str, help_line: str) -> CliError:
    return CliError(ExitCode.FAILURE, message, help_line)


@dataclass(frozen=True)
class ParsedCommand:
    """Grammatically valid subcommand invocation before domain validation."""

    name: str
    positionals: tuple[str, ...]
    options: Mapping[str, str]
    switches: frozenset[str]


@dataclass(frozen=True)
class Endpoint:
    """Validated OpenAI-compatible TTS server endpoint."""

    base_url: str  # scheme://netloc + optional base prefix (without /v1/audio/speech)
    speech_path: str  # full path for POST /v1/audio/speech
    scheme: str  # "https" | "http"
    host: str
    port: int | None
    base_path: str  # prefix before /v1/audio/speech (no trailing slash)
    source: str  # "flag" | "env" | "config"

    @property
    def origin(self) -> str:
        """Scheme and host[:port] without any base path."""
        return self.base_url.removesuffix(self.base_path)

    @property
    def speech_url(self) -> str:
        """Full URL for POST /v1/audio/speech."""
        return f"{self.origin}{self.speech_path}"


@dataclass(frozen=True)
class SecretValue:
    """A resolved secret with its source label; value is excluded from repr()."""

    value: str = field(repr=False)
    source: str  # "flag" | "env" | "config"


@dataclass(frozen=True)
class ResolvedConfig:
    """Effective configuration resolved from flags, env vars, config file, and defaults."""

    config_path: Path
    config_exists: bool
    config_mode_ok: bool | None
    endpoint: Endpoint | None
    voice: str
    voice_source: str  # "flag" | "env" | "config" | "default"
    model: str
    model_source: str  # "flag" | "env" | "config" | "default"
    api_key: SecretValue | None
    player: str
    player_source: str  # "flag" | "env" | "config" | "default"
    mic_courtesy: bool = DEFAULT_MIC_COURTESY
    mic_courtesy_source: str = "default"  # "flag" | "env" | "config" | "default"
    mic_quiet_gap: float = DEFAULT_MIC_QUIET_GAP
    mic_quiet_gap_source: str = "default"  # "flag" | "env" | "config" | "default"


@dataclass(frozen=True)
class SpeechRequest:
    """Validated speech synthesis request."""

    text: str
    model: str
    voice: str
    response_format: str
    speed: float | None = None
    instructions: str | None = None

    def to_payload(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.model,
            "input": self.text,
            "voice": self.voice,
            "response_format": self.response_format,
        }
        if self.speed is not None:
            payload["speed"] = self.speed
        if self.instructions is not None:
            payload["instructions"] = self.instructions
        return payload


@dataclass(frozen=True)
class StreamStats:
    """Timing and byte counters for a completed or cancelled speech stream."""

    total_bytes: int
    ttfa_ms: int | None
    total_ms: int
    cancelled: bool = False

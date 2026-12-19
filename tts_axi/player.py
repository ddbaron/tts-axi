"""Streaming local audio playback for macOS (CoreAudio / CLI) and Linux."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from .contracts import PROG, VALID_FORMATS, failure
from .coreaudio import CoreAudioSink, coreaudio_available


class AudioSink(Protocol):
    """Streaming audio playback sink."""

    name: str

    def write(self, chunk: bytes) -> None: ...
    def finish(self) -> None: ...
    def abort(self) -> None: ...


def _player_binary(player_name: str) -> str:
    return "play" if player_name == "sox" else player_name


def _format_supported_by_player(player_name: str, audio_format: str) -> bool:
    if player_name == "coreaudio":
        return audio_format == "pcm"
    if player_name in ("ffplay", "sox"):
        return True
    if player_name == "afplay":
        return audio_format in ("wav", "mp3", "aac", "flac")
    if player_name in ("pw-play", "paplay"):
        return audio_format in ("pcm", "wav", "flac", "opus")
    if player_name == "aplay":
        return audio_format in ("pcm", "wav")
    return False


def _candidate_order(platform: str, audio_format: str) -> tuple[str, ...]:
    if platform == "darwin":
        if audio_format == "pcm":
            return ("coreaudio", "ffplay", "sox")
        return ("ffplay", "sox", "afplay")
    if platform.startswith("linux"):
        if audio_format == "pcm":
            return ("pw-play", "paplay", "aplay", "ffplay", "sox")
        if audio_format == "wav":
            return ("ffplay", "sox", "pw-play", "paplay", "aplay")
        return ("ffplay", "sox", "pw-play", "paplay")
    return ("ffplay", "sox")


def detect_available_players(
    *,
    audio_format: str = "pcm",
    platform: str | None = None,
    which: Callable[[str], str | None] | None = None,
) -> list[str]:
    """Return available player names for the current platform and audio format."""
    plat = sys.platform if platform is None else platform
    finder = shutil.which if which is None else which
    found: list[str] = []
    for name in _candidate_order(plat, audio_format):
        if not _format_supported_by_player(name, audio_format):
            continue
        if name == "coreaudio":
            if coreaudio_available(plat):
                found.append(name)
        elif finder(_player_binary(name)) is not None:
            found.append(name)
    return found


def resolve_audio_player(
    *,
    requested_player: str,
    audio_format: str,
    platform: str | None = None,
    which: Callable[[str], str | None] | None = None,
) -> str:
    """Resolve a requested player to an available player supporting the format."""
    plat = sys.platform if platform is None else platform
    finder = shutil.which if which is None else which
    if requested_player == "auto":
        available = detect_available_players(
            audio_format=audio_format,
            platform=plat,
            which=finder,
        )
        if not available:
            raise failure(
                f"No supported audio player found for '{audio_format}' playback.",
                "Install ffplay (ffmpeg), sox, or a standard system audio player "
                "(pw-play, paplay, aplay), or use --output FILE to save audio instead.",
            )
        return available[0]

    chosen = requested_player
    if not _format_supported_by_player(chosen, audio_format):
        supported = ", ".join(
            fmt for fmt in VALID_FORMATS if _format_supported_by_player(chosen, fmt)
        )
        if supported:
            help_line = (
                f"Use a format supported by {chosen} ({supported}), --player auto, "
                "or --output FILE."
            )
        else:
            help_line = "Use --player auto or --output FILE."
        raise failure(
            f"Audio player '{chosen}' does not support format '{audio_format}'.",
            help_line,
        )
    if chosen == "coreaudio":
        if not coreaudio_available(plat):
            raise failure(
                "CoreAudio playback is only available on macOS.",
                "Use --player auto or --output FILE.",
            )
    elif finder(_player_binary(chosen)) is None:
        raise failure(
            f"Requested audio player '{chosen}' is not installed on PATH.",
            "Install it, use --player auto, or use --output FILE.",
        )
    return chosen


def build_player_command(player_name: str, audio_format: str, sample_rate: int) -> list[str]:
    """Build the subprocess command line for a streaming CLI audio player."""
    rate = str(sample_rate)
    if player_name == "ffplay":
        base = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error"]
        if audio_format == "pcm":
            return [*base, "-f", "s16le", "-ar", rate, "-ac", "1", "-i", "pipe:0"]
        return [*base, "-i", "pipe:0"]
    if player_name == "sox":
        if audio_format == "pcm":
            return [
                "play",
                "-q",
                "-t",
                "raw",
                "-r",
                rate,
                "-e",
                "signed",
                "-b",
                "16",
                "-c",
                "1",
                "-",
            ]
        return ["play", "-q", "-t", audio_format, "-"]
    if player_name == "pw-play":
        if audio_format == "pcm":
            return ["pw-play", "--raw", "--rate", rate, "--channels", "1", "--format", "s16", "-"]
        return ["pw-play", "-"]
    if player_name == "paplay":
        if audio_format == "pcm":
            return ["paplay", "--raw", f"--rate={rate}", "--channels=1", "--format=s16le"]
        return ["paplay"]
    if player_name == "aplay":
        if audio_format == "pcm":
            return ["aplay", "-q", "-f", "S16_LE", "-r", rate, "-c", "1", "-t", "raw", "-"]
        return ["aplay", "-q", "-"]
    raise failure(
        f"Unsupported streaming command player: {player_name}.",
        f"Use --output FILE to save audio or pick another player with {PROG} say --player auto.",
    )


def _terminate_process(proc: subprocess.Popen[bytes], *, timeout: float = 1.0) -> None:
    """Signal a live child process with bounded terminate-to-kill escalation."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
    except OSError:
        return
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            return
        proc.wait()


class SubprocessStreamSink:
    """Streaming audio player backed by a subprocess reading audio from stdin."""

    buffers_until_finish = False

    def __init__(self, name: str, cmd: list[str], *, align_pcm: bool) -> None:
        self.name = name
        self._align_pcm = align_pcm
        self._carry = b""
        self._lock = threading.Lock()
        self._cancelled = False
        self._finishing = False
        self._closed = False
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise failure(
                f"Could not start audio player '{name}': {exc}.",
                "Verify the player is installed or use --output FILE to save audio instead.",
            ) from None

    def _stderr_summary(self) -> str:
        if self._proc.stderr is None:
            return ""
        try:
            raw = self._proc.stderr.read()
        except OSError:
            return ""
        return raw.decode("utf-8", "replace").strip()

    def write(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._lock:
            if self._cancelled or self._closed or self._finishing:
                return
        data = chunk
        if self._align_pcm:
            data = self._carry + chunk
            if len(data) % 2 == 1:
                self._carry = data[-1:]
                data = data[:-1]
            else:
                self._carry = b""
            if not data:
                return
        assert self._proc.stdin is not None
        try:
            self._proc.stdin.write(data)
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            with self._lock:
                was_cancelled = self._cancelled
            if was_cancelled:
                return
            self._proc.wait()
            detail = self._stderr_summary()
            suffix = f": {detail}" if detail else ""
            with self._lock:
                self._closed = True
            raise failure(
                f"Audio playback failed ({self.name} exited {self._proc.returncode}){suffix}.",
                "Check that an audio output device is available, or use --output FILE.",
            ) from None

    def finish(self) -> None:
        with self._lock:
            if self._cancelled:
                return
            if self._closed or self._finishing:
                return
            self._finishing = True

        try:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass
            code = self._proc.wait()
            with self._lock:
                self._closed = True
                was_cancelled = self._cancelled
            if was_cancelled:
                return
            detail = self._stderr_summary()
            if code != 0:
                suffix = f": {detail}" if detail else ""
                raise failure(
                    f"Audio playback failed ({self.name} exited {code}){suffix}.",
                    "Check that an audio output device is available, or use --output FILE.",
                )
        except BaseException:
            _terminate_process(self._proc)
            with self._lock:
                self._closed = True
            raise

    def abort(self) -> None:
        with self._lock:
            self._cancelled = True
            self._closed = True
            proc = self._proc
        # Signal the live child before touching buffered stdin so abort never
        # blocks behind a concurrent writer.
        _terminate_process(proc)
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass


class AfplayTempFileSink:
    """macOS afplay fallback for non-PCM formats (buffers to a temp file)."""

    name = "afplay"
    buffers_until_finish = True

    def __init__(self, audio_format: str) -> None:
        suffix = f".{audio_format}"
        try:
            fd, tmp_name = tempfile.mkstemp(prefix="tts-axi-", suffix=suffix)
        except OSError as exc:
            raise failure(
                f"Could not create temporary audio file for afplay: {exc}.",
                "Check available disk space and temp directory permissions, "
                "or use --output FILE to save audio instead.",
            ) from None
        self._path = Path(tmp_name)
        try:
            self._file = os.fdopen(fd, "wb")
        except OSError as exc:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                self._path.unlink(missing_ok=True)
            except OSError:
                pass
            raise failure(
                f"Could not open temporary audio file for afplay: {exc}.",
                "Check available disk space and temp directory permissions, "
                "or use --output FILE to save audio instead.",
            ) from None
        self._lock = threading.Lock()
        self._cancelled = False
        self._finishing = False
        self._closed = False
        self._proc: subprocess.Popen[bytes] | None = None

    def _cleanup_temp_file(self) -> None:
        try:
            self._file.close()
        except OSError:
            pass
        try:
            self._path.unlink(missing_ok=True)
        except OSError:
            pass

    def write(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._lock:
            if self._cancelled or self._closed or self._finishing:
                return
        try:
            self._file.write(chunk)
        except OSError as exc:
            self.abort()
            raise failure(
                f"Could not write temporary audio file for afplay: {exc}.",
                "Check available disk space and temp directory permissions, "
                "or use --output FILE to save audio instead.",
            ) from None

    def finish(self) -> None:
        with self._lock:
            if self._cancelled or self._closed or self._finishing:
                return
            self._finishing = True

        proc: subprocess.Popen[bytes] | None = None
        try:
            try:
                self._file.close()
            except OSError as exc:
                raise failure(
                    f"Could not finish temporary audio file for afplay: {exc}.",
                    "Check available disk space and temp directory permissions, "
                    "or use --output FILE to save audio instead.",
                ) from None

            with self._lock:
                if self._cancelled:
                    return
            try:
                proc = subprocess.Popen(
                    ["afplay", str(self._path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            except OSError as exc:
                raise failure(
                    f"Could not start afplay: {exc}.",
                    "Verify afplay is available, use --player ffplay, "
                    "or use --output FILE to save audio instead.",
                ) from None

            cancel_immediately = False
            with self._lock:
                self._proc = proc
                if self._cancelled:
                    cancel_immediately = True
            if cancel_immediately:
                _terminate_process(proc)
                return

            code = proc.wait()
            stderr_raw = b""
            if proc.stderr is not None:
                try:
                    stderr_raw = proc.stderr.read()
                except OSError:
                    stderr_raw = b""
            with self._lock:
                was_cancelled = self._cancelled
            if was_cancelled:
                return
            if code != 0:
                detail = stderr_raw.decode("utf-8", "replace").strip()
                suffix = f": {detail}" if detail else ""
                raise failure(
                    f"Audio playback failed (afplay exited {code}){suffix}.",
                    "Check macOS sound output settings or use --output FILE.",
                )
        except BaseException:
            if proc is not None:
                _terminate_process(proc)
            raise
        finally:
            with self._lock:
                self._proc = None
                self._closed = True
            self._cleanup_temp_file()

    def abort(self) -> None:
        with self._lock:
            self._cancelled = True
            proc = self._proc
            finishing = self._finishing
            if not finishing:
                self._closed = True
        if proc is not None:
            _terminate_process(proc)
        if not finishing:
            self._cleanup_temp_file()


def open_audio_sink(
    *,
    requested_player: str,
    audio_format: str,
    sample_rate: int,
    platform: str | None = None,
    which: Callable[[str], str | None] | None = None,
) -> AudioSink:
    """Select and open a local audio playback sink."""
    chosen = resolve_audio_player(
        requested_player=requested_player,
        audio_format=audio_format,
        platform=platform,
        which=which,
    )

    if chosen == "coreaudio":
        return CoreAudioSink(sample_rate=sample_rate)
    if chosen == "afplay":
        return AfplayTempFileSink(audio_format=audio_format)
    cmd = build_player_command(chosen, audio_format=audio_format, sample_rate=sample_rate)
    return SubprocessStreamSink(chosen, cmd, align_pcm=(audio_format == "pcm"))

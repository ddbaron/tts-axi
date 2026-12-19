"""Offline tests for audio player detection, PCM frame alignment, and error handling."""

from __future__ import annotations

import ctypes
import sys
import tempfile
from pathlib import Path

import pytest

from tts_axi.contracts import CliError, ExitCode
from tts_axi.coreaudio import CoreAudioSink
from tts_axi.player import (
    AfplayTempFileSink,
    SubprocessStreamSink,
    build_player_command,
    detect_available_players,
    open_audio_sink,
)


def test_detect_players_linux_order() -> None:
    installed = {
        "paplay": "/usr/bin/paplay",
        "aplay": "/usr/bin/aplay",
        "ffplay": "/usr/bin/ffplay",
    }
    players = detect_available_players(
        audio_format="pcm",
        platform="linux",
        which=installed.get,
    )
    assert players == ["paplay", "aplay", "ffplay"]


def test_detect_players_macos_non_pcm() -> None:
    installed = {"afplay": "/usr/bin/afplay"}
    players = detect_available_players(
        audio_format="mp3",
        platform="darwin",
        which=installed.get,
    )
    assert players == ["afplay"]


def test_open_audio_sink_no_player_found() -> None:
    with pytest.raises(CliError) as exc_info:
        open_audio_sink(
            requested_player="auto",
            audio_format="pcm",
            sample_rate=24000,
            platform="linux",
            which=lambda _name: None,
        )
    assert exc_info.value.exit_code == ExitCode.FAILURE
    assert "No supported audio player" in exc_info.value.message


def test_build_player_commands() -> None:
    assert "-f" in build_player_command("ffplay", "pcm", 24000)
    assert "24000" in build_player_command("pw-play", "pcm", 24000)
    assert "--rate=24000" in build_player_command("paplay", "pcm", 24000)
    assert "S16_LE" in build_player_command("aplay", "pcm", 24000)
    assert "signed" in build_player_command("sox", "pcm", 24000)


def test_subprocess_sink_aligns_odd_pcm_chunks(tmp_path: Path) -> None:
    out_file = tmp_path / "captured.pcm"
    cmd = [
        sys.executable,
        "-c",
        (f"import sys; data = sys.stdin.buffer.read(); open({str(out_file)!r}, 'wb').write(data)"),
    ]
    sink = SubprocessStreamSink("test-proc", cmd, align_pcm=True)
    # Odd-length chunks should reassemble into aligned 16-bit samples.
    sink.write(b"\x01\x02\x03")
    sink.write(b"\x04\x05\x06")
    sink.finish()
    assert out_file.read_bytes() == b"\x01\x02\x03\x04\x05\x06"


def test_subprocess_sink_nonzero_exit_translated() -> None:
    cmd = [
        sys.executable,
        "-c",
        "import sys; sys.stderr.write('no audio device\\n'); sys.exit(1)",
    ]
    sink = SubprocessStreamSink("aplay", cmd, align_pcm=True)
    with pytest.raises(CliError) as exc_info:
        sink.finish()
    assert exc_info.value.exit_code == ExitCode.FAILURE
    assert "no audio device" in exc_info.value.message


@pytest.mark.parametrize(
    ("platform", "audio_format", "binary", "expected"),
    [
        ("linux", "mp3", "pw-play", []),
        ("linux", "aac", "pw-play", []),
        ("linux", "aac", "paplay", []),
        ("darwin", "opus", "afplay", []),
        ("linux", "wav", "pw-play", ["pw-play"]),
        ("darwin", "mp3", "afplay", ["afplay"]),
    ],
)
def test_detect_players_respects_format_support(
    platform: str, audio_format: str, binary: str, expected: list[str]
) -> None:
    installed = {binary: f"/usr/bin/{binary}"}
    assert (
        detect_available_players(
            audio_format=audio_format,
            platform=platform,
            which=installed.get,
        )
        == expected
    )


def test_open_audio_sink_auto_rejects_only_incompatible_player() -> None:
    installed = {"pw-play": "/usr/bin/pw-play"}
    with pytest.raises(CliError) as exc_info:
        open_audio_sink(
            requested_player="auto",
            audio_format="mp3",
            sample_rate=24000,
            platform="linux",
            which=installed.get,
        )
    assert exc_info.value.exit_code == ExitCode.FAILURE
    assert "No supported audio player" in exc_info.value.message


def test_unsupported_format_help_lists_supported_formats() -> None:
    with pytest.raises(CliError) as exc_info:
        open_audio_sink(
            requested_player="afplay",
            audio_format="pcm",
            sample_rate=24000,
            platform="darwin",
            which=lambda _name: "/usr/bin/afplay",
        )
    assert exc_info.value.exit_code == ExitCode.FAILURE
    assert "does not support format 'pcm'" in exc_info.value.message
    assert "--format pcm" not in exc_info.value.help_line
    assert "wav" in exc_info.value.help_line
    assert "mp3" in exc_info.value.help_line


def test_auto_detection_skips_incompatible_first_candidate() -> None:
    installed = {"pw-play": "/usr/bin/pw-play", "ffplay": "/usr/bin/ffplay"}
    players = detect_available_players(
        audio_format="mp3",
        platform="linux",
        which=installed.get,
    )
    assert players == ["ffplay"]


def test_afplay_sink_init_oserror_translated(monkeypatch) -> None:
    def fail_mkstemp(**_kwargs):
        raise OSError("read-only temp dir")

    monkeypatch.setattr("tts_axi.player.tempfile.mkstemp", fail_mkstemp)
    with pytest.raises(CliError) as exc_info:
        open_audio_sink(
            requested_player="afplay",
            audio_format="mp3",
            sample_rate=24000,
            platform="darwin",
            which=lambda _name: "/usr/bin/afplay",
        )
    assert exc_info.value.exit_code == ExitCode.FAILURE
    assert "temporary audio file" in exc_info.value.message


def _make_afplay_sink(tmp_path: Path, monkeypatch) -> tuple[AfplayTempFileSink, Path]:
    real_mkstemp = tempfile.mkstemp
    created: list[Path] = []

    def mkstemp(**_kwargs):
        fd, name = real_mkstemp(dir=tmp_path, prefix="tts-axi-", suffix=".mp3")
        created.append(Path(name))
        return fd, name

    monkeypatch.setattr("tts_axi.player.tempfile.mkstemp", mkstemp)
    sink = open_audio_sink(
        requested_player="afplay",
        audio_format="mp3",
        sample_rate=24000,
        platform="darwin",
        which=lambda _name: "/usr/bin/afplay",
    )
    assert isinstance(sink, AfplayTempFileSink)
    return sink, created[0]


def test_afplay_sink_write_oserror_translated(tmp_path: Path, monkeypatch) -> None:
    sink, created = _make_afplay_sink(tmp_path, monkeypatch)

    class FailingFile:
        def write(self, _data: bytes) -> None:
            raise OSError("disk full")

        def close(self) -> None:
            return None

    sink._file.close()
    sink._file = FailingFile()
    with pytest.raises(CliError) as exc_info:
        sink.write(b"abc")
    assert exc_info.value.exit_code == ExitCode.FAILURE
    assert "temporary audio file" in exc_info.value.message
    assert not created.exists()


def test_afplay_sink_finish_oserror_translated(tmp_path: Path, monkeypatch) -> None:
    sink, created = _make_afplay_sink(tmp_path, monkeypatch)

    def fail_run(*_args, **_kwargs):
        raise OSError("exec failed")

    monkeypatch.setattr("tts_axi.player.subprocess.run", fail_run)
    sink.write(b"abc")
    with pytest.raises(CliError) as exc_info:
        sink.finish()
    assert exc_info.value.exit_code == ExitCode.FAILURE
    assert "afplay" in exc_info.value.message
    assert not created.exists()


def test_coreaudio_finish_stall_raises_and_disposes() -> None:
    class FakeCond:
        def __enter__(self) -> FakeCond:
            return self

        def __exit__(self, *_args) -> None:
            return None

        def wait_for(self, _predicate, timeout: float | None = None) -> bool:
            assert timeout == 60.0
            return False

    class FakeAudioToolbox:
        def __init__(self) -> None:
            self.stopped = False
            self.disposed = False

        def AudioQueueFlush(self, _aq) -> int:
            return 0

        def AudioQueueStop(self, _aq, _immediate) -> int:
            self.stopped = True
            return 0

        def AudioQueueDispose(self, _aq, _immediate) -> int:
            self.disposed = True
            return 0

    sink = object.__new__(CoreAudioSink)
    sink._started = True
    sink._closed = False
    sink._in_flight = 1
    sink._aq = ctypes.c_void_p(1)
    sink._cond = FakeCond()
    sink._at = FakeAudioToolbox()
    with pytest.raises(CliError) as exc_info:
        sink.finish()
    assert exc_info.value.exit_code == ExitCode.FAILURE
    assert "stalled" in exc_info.value.message
    assert sink._closed is True
    assert sink._at.stopped is True
    assert sink._at.disposed is True

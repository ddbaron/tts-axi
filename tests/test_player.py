"""Offline tests for audio player detection, PCM frame alignment, and error handling."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from tts_axi.contracts import CliError, ExitCode
from tts_axi.player import (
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

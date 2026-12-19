"""Offline tests for audio player detection, PCM frame alignment, and error handling."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import tempfile
import threading
from collections import deque
from pathlib import Path

import pytest

from tts_axi.contracts import CliError, ExitCode
from tts_axi.coreaudio import CoreAudioSink, _AudioQueueBuffer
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

    def fail_popen(*_args, **_kwargs):
        raise OSError("exec failed")

    monkeypatch.setattr("tts_axi.player.subprocess.Popen", fail_popen)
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


def _make_fake_coreaudio_sink(fake_at, *, buffer_count: int = 1) -> tuple[CoreAudioSink, list]:
    sink = object.__new__(CoreAudioSink)
    sink._sample_rate = 24000
    sink._carry = b""
    sink._free_bufs = deque()
    sink._cond = threading.Condition()
    sink._in_flight = 0
    sink._started = False
    sink._closed = False
    sink._cancelled = False
    sink._active_ops = 0
    sink._stop_called = False
    sink._disposed = False
    sink._aq = ctypes.c_void_p(1)
    sink._at = fake_at
    backing_arrays = []
    for _ in range(buffer_count):
        raw = (ctypes.c_uint8 * 64)()
        backing_arrays.append(raw)
        buf = _AudioQueueBuffer(
            mAudioDataBytesCapacity=64,
            mAudioData=ctypes.cast(raw, ctypes.c_void_p),
            mAudioDataByteSize=0,
        )
        sink._free_bufs.append(ctypes.pointer(buf))
    return sink, backing_arrays


def test_coreaudio_abort_wakes_blocked_write_and_disposes_once() -> None:
    class FakeAT:
        def __init__(self) -> None:
            self.stop_calls = 0
            self.dispose_calls = 0

        def AudioQueueStop(self, _aq, _imm) -> int:
            self.stop_calls += 1
            return 0

        def AudioQueueDispose(self, _aq, _imm) -> int:
            self.dispose_calls += 1
            return 0

    fake_at = FakeAT()
    # Zero free buffers simulates buffer starvation in write().
    sink, _ = _make_fake_coreaudio_sink(fake_at, buffer_count=0)
    sink._started = True

    writer_done = threading.Event()
    writer_err: list[BaseException] = []

    def run_writer() -> None:
        try:
            sink.write(b"\x01\x02" * 8)
        except BaseException as exc:  # pragma: no cover - assertion below
            writer_err.append(exc)
        finally:
            writer_done.set()

    t = threading.Thread(target=run_writer)
    t.start()
    # Wait briefly until writer is waiting on _cond, then abort.
    assert not writer_done.wait(timeout=0.05)
    sink.abort()
    assert writer_done.wait(timeout=2.0)
    t.join(timeout=2.0)
    assert writer_err == []
    assert fake_at.stop_calls == 1
    assert fake_at.dispose_calls == 1


def test_coreaudio_abort_waits_for_in_flight_writer_and_avoids_callback_deadlock() -> None:
    writer_in_enqueue = threading.Event()
    release_writer = threading.Event()
    stop_called = threading.Event()
    disposed_while_writer_active: list[bool] = []

    class FakeAT:
        def __init__(self) -> None:
            self.stop_calls = 0
            self.dispose_calls = 0
            self.sink_ref: CoreAudioSink | None = None
            self.enqueued_buf = None

        def AudioQueueEnqueueBuffer(self, _aq, buf, _n, _desc) -> int:
            self.enqueued_buf = buf
            writer_in_enqueue.set()
            release_writer.wait(timeout=2.0)
            return 0

        def AudioQueueStart(self, _aq, _ts) -> int:
            return 0

        def AudioQueueStop(self, _aq, _imm) -> int:
            self.stop_calls += 1
            stop_called.set()
            # Simulate CoreAudio invoking a pending buffer callback synchronously
            # during AudioQueueStop — must NOT deadlock on self._cond!
            assert self.sink_ref is not None
            if self.enqueued_buf is not None:
                self.sink_ref._on_buffer_done(ctypes.c_void_p(), _aq, self.enqueued_buf)
            return 0

        def AudioQueueDispose(self, _aq, _imm) -> int:
            assert self.sink_ref is not None
            disposed_while_writer_active.append(self.sink_ref._active_ops > 0)
            self.dispose_calls += 1
            return 0

    fake_at = FakeAT()
    sink, _backing = _make_fake_coreaudio_sink(fake_at, buffer_count=1)
    sink._started = True
    fake_at.sink_ref = sink

    writer = threading.Thread(target=sink.write, args=(b"\x01\x02" * 8,))
    writer.start()
    assert writer_in_enqueue.wait(timeout=2.0)

    aborter = threading.Thread(target=sink.abort)
    aborter.start()
    assert stop_called.wait(timeout=2.0)
    # Dispose must wait until the active writer exits enqueue.
    assert fake_at.dispose_calls == 0

    release_writer.set()
    writer.join(timeout=2.0)
    aborter.join(timeout=2.0)
    assert not writer.is_alive()
    assert not aborter.is_alive()
    assert fake_at.stop_calls == 1
    assert fake_at.dispose_calls == 1
    assert disposed_while_writer_active == [False]


def test_coreaudio_abort_wakes_blocked_finish_drain() -> None:
    flushed = threading.Event()

    class FakeAT:
        def __init__(self) -> None:
            self.stop_calls = 0
            self.dispose_calls = 0
            self.sink_ref: CoreAudioSink | None = None

        def AudioQueueFlush(self, _aq) -> int:
            flushed.set()
            return 0

        def AudioQueueStop(self, _aq, _imm) -> int:
            self.stop_calls += 1
            assert self.sink_ref is not None
            # Verify callback during stop does not deadlock finish().
            with self.sink_ref._cond:
                self.sink_ref._in_flight = 0
                self.sink_ref._notify_all()
            return 0

        def AudioQueueDispose(self, _aq, _imm) -> int:
            self.dispose_calls += 1
            return 0

    fake_at = FakeAT()
    sink, _ = _make_fake_coreaudio_sink(fake_at, buffer_count=1)
    sink._started = True
    sink._in_flight = 1
    fake_at.sink_ref = sink

    finish_err: list[BaseException] = []

    def run_finish() -> None:
        try:
            sink.finish()
        except BaseException as exc:  # pragma: no cover - assertion below
            finish_err.append(exc)

    finisher = threading.Thread(target=run_finish)
    finisher.start()
    assert flushed.wait(timeout=2.0)
    sink.abort()
    finisher.join(timeout=2.0)
    assert not finisher.is_alive()
    assert finish_err == []
    assert fake_at.dispose_calls == 1


def test_subprocess_abort_terminates_live_child_during_drain() -> None:
    # Child reads stdin to EOF, then sleeps (simulating buffered audio drain).
    cmd = [sys.executable, "-c", "import sys, time; sys.stdin.buffer.read(); time.sleep(30)"]
    sink = SubprocessStreamSink("test-drain", cmd, align_pcm=False)
    sink.write(b"audio-bytes")

    finish_done = threading.Event()
    finish_err: list[BaseException] = []

    def run_finish() -> None:
        try:
            sink.finish()
        except BaseException as exc:  # pragma: no cover - assertion below
            finish_err.append(exc)
        finally:
            finish_done.set()

    t = threading.Thread(target=run_finish)
    t.start()
    assert not finish_done.wait(timeout=0.1)
    sink.abort()
    assert finish_done.wait(timeout=3.0)
    t.join(timeout=2.0)
    assert finish_err == []
    assert sink._proc.poll() is not None


def test_subprocess_abort_unblocks_blocked_write_cleanly() -> None:
    # Child never reads stdin; writing a large chunk fills the pipe buffer and blocks.
    cmd = [sys.executable, "-c", "import time; time.sleep(30)"]
    sink = SubprocessStreamSink("test-blocked-write", cmd, align_pcm=False)
    write_done = threading.Event()
    write_err: list[BaseException] = []

    def run_write() -> None:
        try:
            for _ in range(32):
                sink.write(b"\x00" * 65536)
        except BaseException as exc:  # pragma: no cover - assertion below
            write_err.append(exc)
        finally:
            write_done.set()

    t = threading.Thread(target=run_write)
    t.start()
    assert not write_done.wait(timeout=0.1)
    sink.abort()
    assert write_done.wait(timeout=3.0)
    t.join(timeout=2.0)
    assert write_err == []
    assert sink._proc.poll() is not None


def test_afplay_abort_during_playback_terminates_and_cleans_temp_file(
    tmp_path: Path, monkeypatch
) -> None:
    sink, created = _make_afplay_sink(tmp_path, monkeypatch)
    real_popen = subprocess.Popen
    started = threading.Event()

    def fake_popen(_cmd, **kwargs):
        started.set()
        return real_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)

    monkeypatch.setattr("tts_axi.player.subprocess.Popen", fake_popen)
    sink.write(b"fake-mp3-data")

    finish_err: list[BaseException] = []

    def run_finish() -> None:
        try:
            sink.finish()
        except BaseException as exc:  # pragma: no cover - assertion below
            finish_err.append(exc)

    t = threading.Thread(target=run_finish)
    t.start()
    assert started.wait(timeout=2.0)
    # Give finish() a moment to publish _proc, then abort.
    for _ in range(50):
        if sink._proc is not None:
            break
        threading.Event().wait(0.01)
    sink.abort()
    t.join(timeout=3.0)
    assert not t.is_alive()
    assert finish_err == []
    assert not created.exists()


def test_afplay_abort_racing_popen_launch_terminates_and_cleans_temp_file(
    tmp_path: Path, monkeypatch
) -> None:
    sink, created = _make_afplay_sink(tmp_path, monkeypatch)
    real_popen = subprocess.Popen
    spawned_procs: list[subprocess.Popen[bytes]] = []

    def racing_popen(_cmd, **kwargs):
        proc = real_popen([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        spawned_procs.append(proc)
        # Abort fires before Popen returns and publishes _proc.
        sink.abort()
        return proc

    monkeypatch.setattr("tts_axi.player.subprocess.Popen", racing_popen)
    sink.write(b"fake-mp3-data")
    sink.finish()
    assert len(spawned_procs) == 1
    assert spawned_procs[0].poll() is not None
    assert not created.exists()

"""Shared fixtures for offline tts-axi tests."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import toon_format

from tts_axi.cli import run_cli


@dataclass
class RecordedRequest:
    method: str
    path: str
    headers: dict[str, str]
    body: dict[str, Any] | None


@dataclass
class FakeTTSState:
    """Mutable behavior knobs for the local fake OpenAI-compatible TTS server."""

    chunks: list[bytes] = field(default_factory=lambda: [b"\x01\x02" * 64, b"\x03\x04" * 64])
    chunk_delay: float = 0.0
    speech_status: int = 200
    speech_error_body: bytes = b'{"error": {"message": "synthetic server error"}}'
    speech_error_stall_seconds: float = 0.0
    speech_error_truncate: bool = False
    speech_content_length: int | None = None
    speech_close_connection: bool = False
    health_status: int = 200
    models_status: int = 200
    get_delay: float = 0.0
    required_bearer: str | None = None
    chunk_gate: threading.Event | None = None
    chunk_gate_wait_succeeded: bool | None = None
    speech_request_received: threading.Event | None = None
    speech_first_chunk_gate: threading.Event | None = None
    requests: list[RecordedRequest] = field(default_factory=list)


class FakeTTSServer:
    """Local threaded HTTP server implementing /v1/audio/speech, /health, and /v1/models."""

    def __init__(self, state: FakeTTSState) -> None:
        self.state = state
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _check_auth(self) -> bool:
                expected = outer.state.required_bearer
                if expected is None:
                    return True
                return self.headers.get("Authorization") == f"Bearer {expected}"

            def do_GET(self) -> None:
                outer.state.requests.append(
                    RecordedRequest("GET", self.path, dict(self.headers), None)
                )
                if outer.state.get_delay > 0:
                    time.sleep(outer.state.get_delay)
                if not self._check_auth():
                    payload = b'{"error": {"message": "unauthorized"}}'
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if self.path.endswith("/health"):
                    status = outer.state.health_status
                    payload = b'{"status": "ok"}' if status == 200 else b'{"detail": "not found"}'
                elif self.path.endswith("/v1/models"):
                    status = outer.state.models_status
                    payload = b'{"data": []}' if status == 200 else b'{"detail": "error"}'
                else:
                    status = 404
                    payload = b'{"detail": "not found"}'

                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b""
                parsed = json.loads(raw.decode("utf-8")) if raw else None
                outer.state.requests.append(
                    RecordedRequest("POST", self.path, dict(self.headers), parsed)
                )
                if not self._check_auth():
                    auth = self.headers.get("Authorization", "")
                    payload = json.dumps({"error": {"message": f"invalid api key: {auth}"}}).encode(
                        "utf-8"
                    )
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if outer.state.speech_status != 200:
                    payload = outer.state.speech_error_body
                    stalling = outer.state.speech_error_stall_seconds > 0
                    truncated = outer.state.speech_error_truncate
                    declared_length = (
                        len(payload) + (16 if stalling else 0) + (100 if truncated else 0)
                    )
                    self.send_response(outer.state.speech_status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(declared_length))
                    if stalling or truncated:
                        self.close_connection = True
                    self.end_headers()
                    self.wfile.write(payload)
                    self.wfile.flush()
                    if stalling:
                        time.sleep(outer.state.speech_error_stall_seconds)
                    return

                if outer.state.speech_request_received is not None:
                    outer.state.speech_request_received.set()
                if outer.state.speech_first_chunk_gate is not None:
                    outer.state.speech_first_chunk_gate.wait(timeout=5.0)

                if outer.state.speech_content_length is not None:
                    payload = b"".join(outer.state.chunks)
                    declared = outer.state.speech_content_length
                    if len(payload) > declared:
                        payload = payload[:declared]
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(declared))
                    if len(payload) < declared:
                        self.close_connection = True
                    self.end_headers()
                    self.wfile.write(payload)
                    self.wfile.flush()
                    return

                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                if outer.state.speech_close_connection:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                else:
                    self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for idx, chunk in enumerate(outer.state.chunks):
                    if idx > 0 and outer.state.chunk_gate is not None:
                        outer.state.chunk_gate_wait_succeeded = outer.state.chunk_gate.wait(
                            timeout=5.0
                        )
                    if idx > 0 and outer.state.chunk_delay > 0:
                        time.sleep(outer.state.chunk_delay)
                    try:
                        if outer.state.speech_close_connection:
                            self.wfile.write(chunk)
                        else:
                            header = f"{len(chunk):x}\r\n".encode("ascii")
                            self.wfile.write(header + chunk + b"\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                if not outer.state.speech_close_connection:
                    try:
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


@pytest.fixture
def fake_tts() -> Iterator[FakeTTSServer]:
    server = FakeTTSServer(FakeTTSState())
    try:
        yield server
    finally:
        server.close()


class RecordingSink:
    """In-memory AudioSink for offline playback tests."""

    def __init__(self, name: str = "fake-player", on_write: Any = None) -> None:
        self.name = name
        self.chunks: list[bytes] = []
        self.finished = False
        self.aborted = False
        self._on_write = on_write

    def write(self, chunk: bytes) -> None:
        self.chunks.append(chunk)
        if self._on_write is not None:
            self._on_write(chunk)

    def finish(self) -> None:
        self.finished = True

    def abort(self) -> None:
        self.aborted = True


class FakeMicProbe:
    """Offline MicProbe double for tests without a real microphone."""

    def __init__(
        self,
        *,
        supported: bool = True,
        active: bool | None = False,
        sequence: list[bool | None] | None = None,
    ) -> None:
        self._supported = supported
        self._active = active
        self._sequence = list(sequence) if sequence is not None else None
        self.supported_calls = 0
        self.active_calls = 0

    def is_supported(self) -> bool:
        self.supported_calls += 1
        return self._supported

    def is_input_active(self) -> bool | None:
        self.active_calls += 1
        if self._sequence is not None:
            if len(self._sequence) > 1:
                return self._sequence.pop(0)
            return self._sequence[0]
        return self._active


def invoke_cli(
    argv: list[str],
    *,
    env: dict[str, str] | None = None,
    stdin_text: str = "",
    stdin_isatty: bool = True,
    home: Path | None = None,
    sink_factory: Any = None,
    mic_probe: Any = None,
) -> tuple[int, dict[str, Any] | str, str]:
    """Run tts-axi in-process and decode TOON output (or raw string for --version)."""
    buf = io.BytesIO()
    code = run_cli(
        argv,
        environ={} if env is None else env,
        stdin_stream=io.StringIO(stdin_text),
        stdin_isatty=stdin_isatty,
        stdout_stream=buf,
        home=home,
        sink_factory=sink_factory,
        mic_probe=FakeMicProbe(supported=True, active=False) if mic_probe is None else mic_probe,
    )
    raw = buf.getvalue().decode("utf-8")
    if len(argv) == 1 and argv[0] in ("--version", "-v", "-V"):
        return code, raw.strip(), raw
    decoded = toon_format.decode(raw)
    assert isinstance(decoded, dict)
    return code, decoded, raw


def decode_toon(text: str) -> dict[str, Any]:
    decoded = toon_format.decode(text)
    assert isinstance(decoded, dict), f"Expected TOON mapping, got {type(decoded)}: {decoded!r}"
    return decoded


def _hook_environment(tmp_path: Path) -> tuple[Path, Path, dict[str, str], Path]:
    project = tmp_path / "project"
    project.mkdir()
    home = tmp_path / "home"
    home.mkdir()
    env = {
        "HOME": str(home),
        "PATH": os.defpath,
        "TTS_AXI_CONFIG": str(home / "config.json"),
    }
    return project, home, env, Path(sys.executable).with_name("tts-axi")


def _setup(
    executable: Path,
    project: Path,
    env: dict[str, str],
    *args: str,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(executable), "setup", "hooks", *args],
        cwd=project,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if check:
        assert proc.returncode == 0, proc.stdout
    return proc

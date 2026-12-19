"""Offline tests for `tts-axi say` streaming playback, file output, and error handling."""

from __future__ import annotations

import json
import socket
import ssl
import threading
import time
from pathlib import Path

from tests.conftest import FakeMicProbe, FakeTTSServer, RecordingSink, invoke_cli
from tts_axi import transport
from tts_axi.contracts import Endpoint, SpeechRequest
from tts_axi.transport import _extract_error_detail


def test_say_streams_first_chunk_before_response_finishes(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    """Verify chunk 1 reaches the audio sink BEFORE the server is allowed to send chunk 2."""
    gate = threading.Event()
    fake_tts.state.chunk_gate = gate
    fake_tts.state.chunks = [b"\x10\x20" * 32, b"\x30\x40" * 32]

    first_chunk_seen = threading.Event()
    sink = RecordingSink(on_write=lambda _chunk: (first_chunk_seen.set(), gate.set()))

    code, doc, _ = invoke_cli(
        [
            "say",
            "--endpoint",
            fake_tts.url,
            "--voice",
            "narrator",
            "--model",
            "breeze-tts-2",
            "--speed",
            "1.15",
            "--instructions",
            "Speak clearly",
            "Hello streaming world",
        ],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 0
    assert first_chunk_seen.is_set()
    assert fake_tts.state.chunk_gate_wait_succeeded is True
    assert sink.finished is True
    assert sink.aborted is False
    assert b"".join(sink.chunks) == b"\x10\x20" * 32 + b"\x30\x40" * 32

    assert isinstance(doc, dict)
    assert doc["ok"] is True
    assert doc["mode"] == "play"
    assert doc["player"] == "fake-player"
    assert doc["bytes"] == 128
    assert doc["chars"] == len("Hello streaming world")
    assert doc["ttfa_ms"] >= 0

    req = fake_tts.state.requests[-1]
    assert req.path == "/v1/audio/speech"
    assert req.body == {
        "model": "breeze-tts-2",
        "input": "Hello streaming world",
        "voice": "narrator",
        "response_format": "pcm",
        "speed": 1.15,
        "instructions": "Speak clearly",
    }


def test_say_reads_from_stdin_and_omits_optional_fields(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    sink = RecordingSink()
    code, doc, _ = invoke_cli(
        ["say"],
        env={"TTS_AXI_ENDPOINT": fake_tts.url},
        stdin_text="Spoken from stdin\n",
        stdin_isatty=False,
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["ok"] is True
    req = fake_tts.state.requests[-1]
    assert req.body == {
        "model": "tts-1",
        "input": "Spoken from stdin",
        "voice": "alloy",
        "response_format": "pcm",
    }


def test_say_writes_to_file_and_infers_format(fake_tts: FakeTTSServer, tmp_path: Path) -> None:
    out_file = tmp_path / "nested" / "clip.wav"
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "--output", str(out_file), "Save this audio"],
        home=tmp_path,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["mode"] == "file"
    assert doc["format"] == "wav"
    assert out_file.exists()
    assert out_file.read_bytes() == b"".join(fake_tts.state.chunks)
    assert fake_tts.state.requests[-1].body["response_format"] == "wav"  # type: ignore[index]


def test_say_empty_and_missing_input_errors(fake_tts: FakeTTSServer, tmp_path: Path) -> None:
    code1, doc1, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url],
        stdin_isatty=True,
        home=tmp_path,
    )
    assert code1 == 2
    assert isinstance(doc1, dict)
    assert "No text provided" in doc1["error"]

    code2, doc2, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "   \n  "],
        home=tmp_path,
    )
    assert code2 == 2
    assert isinstance(doc2, dict)
    assert "empty" in doc2["error"].lower()

    code3, doc3, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "--text", "a", "b"],
        home=tmp_path,
    )
    assert code3 == 2
    assert isinstance(doc3, dict)
    assert "not both" in doc3["error"]


def test_say_server_errors_and_secret_redaction(fake_tts: FakeTTSServer, tmp_path: Path) -> None:
    fake_tts.state.required_bearer = "expected-key"
    bad_key = "wrong-secret-key-xyz"
    sink = RecordingSink()
    code, doc, raw = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "--api-key", bad_key, "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert sink.aborted is True
    assert sink.finished is False
    assert isinstance(doc, dict)
    assert "401" in doc["error"]
    assert "[REDACTED]" in doc["error"]
    assert "[REDACTED]" in raw
    assert bad_key not in raw


def test_say_long_error_detail_straddling_secret_is_redacted(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    bad_key = "wrong-secret-key-xyz"
    message = "x" * 160 + f"Authorization: Bearer {bad_key}"
    fake_tts.state.speech_status = 401
    fake_tts.state.speech_error_body = json.dumps({"error": {"message": message}}).encode("utf-8")
    sink = RecordingSink()
    code, doc, raw = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "--api-key", bad_key, "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert sink.aborted is True
    assert isinstance(doc, dict)
    assert "401" in doc["error"]
    assert "[REDACTED]" in raw
    assert bad_key not in raw
    assert bad_key[:10] not in raw


def test_say_capped_error_body_does_not_leak_secret_prefix(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    bad_key = "wrong-secret-key-xyz"
    metadata = b'{"error": {"message": "'
    auth_prefix = b"Authorization: Bearer "
    filler = b"x" * (4092 - len(metadata) - len(auth_prefix))
    body = metadata + filler + auth_prefix + bad_key.encode() + b'"}'
    assert body.index(bad_key.encode()) == 4092
    assert len(body) > 4096
    fake_tts.state.speech_status = 401
    fake_tts.state.speech_error_body = body
    sink = RecordingSink()
    code, doc, raw = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "--api-key", bad_key, "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert sink.aborted is True
    assert isinstance(doc, dict)
    assert "401" in doc["error"]
    assert bad_key[:4] not in raw
    assert bad_key not in raw


def test_say_incomplete_error_body_does_not_leak_secret_prefix(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    bad_key = "wrong-secret-key-xyz"
    payload = (
        b'{"error": {"message": "Authorization: Bearer ' + bad_key[:12].encode("utf-8") + b'"}}'
    )
    assert len(payload) < 4096
    fake_tts.state.speech_status = 401
    fake_tts.state.speech_error_body = payload
    fake_tts.state.speech_error_truncate = True
    sink = RecordingSink()
    code, doc, raw = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "--api-key", bad_key, "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert sink.aborted is True
    assert isinstance(doc, dict)
    assert "401" in doc["error"]
    assert bad_key[:8] not in raw
    assert bad_key not in raw


def test_say_tls_failure_is_translated(tmp_path: Path, monkeypatch) -> None:
    class FailingConnection:
        def request(self, *_args, **_kwargs) -> None:
            raise ssl.SSLCertVerificationError(1, "certificate verify failed")

        def getresponse(self):
            raise AssertionError("getresponse should not be reached")

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "tts_axi.transport._open_connection",
        lambda *_args, **_kwargs: FailingConnection(),
    )
    sink = RecordingSink()
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", "https://self-signed.example/tts", "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert sink.aborted is True
    assert isinstance(doc, dict)
    assert "TLS error" in doc["error"]
    assert "https://self-signed.example/tts" in doc["error"]
    assert "https://self-signed.example/tts" in doc["help"][0]


def test_say_server_unreachable_preserves_endpoint_base_path(tmp_path: Path) -> None:
    sink = RecordingSink()
    endpoint = "http://127.0.0.1:1/tts"
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", endpoint, "--timeout", "1", "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert isinstance(doc, dict)
    assert endpoint in doc["error"]


def test_say_server_unreachable(tmp_path: Path) -> None:
    sink = RecordingSink()
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", "http://127.0.0.1:1", "--timeout", "1", "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert sink.aborted is True
    assert isinstance(doc, dict)
    assert doc["error"]
    assert doc["help"]


def test_say_complete_fixed_length_response_succeeds(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    payload = b"\x05\x06" * 64
    fake_tts.state.chunks = [payload]
    fake_tts.state.speech_content_length = len(payload)
    sink = RecordingSink()
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["ok"] is True
    assert sink.finished is True
    assert b"".join(sink.chunks) == payload


def test_say_truncated_fixed_length_response_fails(fake_tts: FakeTTSServer, tmp_path: Path) -> None:
    payload = b"\x10\x20" * 64
    fake_tts.state.chunks = [payload]
    fake_tts.state.speech_content_length = len(payload) + 500
    sink = RecordingSink()
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert isinstance(doc, dict)
    assert "incomplete" in doc["error"].lower()
    assert sink.aborted is True
    assert sink.finished is False


def test_say_truncated_fixed_length_file_output_preserves_target(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    payload = b"\x10\x20" * 64
    fake_tts.state.chunks = [payload]
    fake_tts.state.speech_content_length = len(payload) + 500
    output = tmp_path / "clip.wav"
    output.write_bytes(b"existing")
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "--output", str(output), "Hello"],
        home=tmp_path,
    )
    assert code == 1
    assert isinstance(doc, dict)
    assert "incomplete" in doc["error"].lower()
    assert output.read_bytes() == b"existing"


def test_say_error_response_body_timeout_is_translated(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    fake_tts.state.speech_status = 500
    fake_tts.state.speech_error_body = b'{"error": {"message": "stalled"}}'
    fake_tts.state.speech_error_stall_seconds = 1.0
    sink = RecordingSink()
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "--timeout", "0.3", "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert sink.aborted is True
    assert isinstance(doc, dict)
    assert "HTTP 500" in doc["error"]


def test_say_empty_audio_response_fails(fake_tts: FakeTTSServer, tmp_path: Path) -> None:
    fake_tts.state.chunks = []
    sink = RecordingSink()
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert sink.aborted is True
    assert isinstance(doc, dict)
    assert "empty audio" in doc["error"].lower()


def test_say_unwraps_fastapi_dict_detail_error(fake_tts: FakeTTSServer, tmp_path: Path) -> None:
    fake_tts.state.speech_status = 400
    fake_tts.state.speech_error_body = json.dumps(
        {
            "detail": {
                "error": "validation_error",
                "message": "Voice 'bad_voice' not found.",
                "type": "invalid_request_error",
            }
        }
    ).encode("utf-8")
    sink = RecordingSink()
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert sink.aborted is True
    assert isinstance(doc, dict)
    assert "HTTP 400: Voice 'bad_voice' not found." in doc["error"]
    assert "validation_error" not in doc["error"]


def test_say_unwraps_fastapi_list_detail_error(fake_tts: FakeTTSServer, tmp_path: Path) -> None:
    fake_tts.state.speech_status = 422
    fake_tts.state.speech_error_body = json.dumps(
        {
            "detail": [
                {
                    "type": "less_than_equal",
                    "loc": ["body", "speed"],
                    "msg": "Input should be less than or equal to 4",
                }
            ]
        }
    ).encode("utf-8")
    sink = RecordingSink()
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "Hello"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert sink.aborted is True
    assert isinstance(doc, dict)
    assert "HTTP 422: Input should be less than or equal to 4." in doc["error"]
    assert "less_than_equal" not in doc["error"]


def test_extract_error_detail_handles_nested_detail_shapes() -> None:
    assert (
        _extract_error_detail(
            json.dumps({"detail": {"message": "  Unsupported model  "}}).encode("utf-8")
        )
        == "Unsupported model"
    )
    assert (
        _extract_error_detail(
            json.dumps({"detail": [{"msg": "  Field required  "}]}).encode("utf-8")
        )
        == "Field required"
    )
    assert (
        _extract_error_detail(
            json.dumps({"detail": [{"message": "Invalid voice"}]}).encode("utf-8")
        )
        == "Invalid voice"
    )
    assert (
        _extract_error_detail(json.dumps({"detail": ["Bad request"]}).encode("utf-8"))
        == "Bad request"
    )
    assert (
        _extract_error_detail(
            json.dumps({"detail": [], "message": "Fallback message"}).encode("utf-8")
        )
        == "Fallback message"
    )
    raw_fallback = json.dumps({"detail": {"code": 400}})
    assert _extract_error_detail(raw_fallback.encode("utf-8")) == raw_fallback


def test_say_waits_for_active_mic_and_reports_waited_ms(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    # Active initially, then clears cleanly.
    probe = FakeMicProbe(supported=True, sequence=[True, False, False, False])
    sink = RecordingSink()
    code, doc, _ = invoke_cli(
        [
            "say",
            "--endpoint",
            fake_tts.url,
            "--mic-quiet-gap",
            "0.05",
            "Wait for me",
        ],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
        mic_probe=probe,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["ok"] is True
    assert doc["waited_for_mic_ms"] >= 50
    assert "interrupted_by_mic" not in doc
    assert sink.finished is True
    assert sink.aborted is False


def test_say_gates_first_audio_when_mic_opens_during_synthesis(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    request_seen = threading.Event()
    first_chunk_gate = threading.Event()
    fake_tts.state.speech_request_received = request_seen
    fake_tts.state.speech_first_chunk_gate = first_chunk_gate
    mic_active = threading.Event()
    mic_observed = threading.Event()
    closed_at: list[float] = []
    write_times: list[float] = []

    class DynamicProbe:
        def is_supported(self) -> bool:
            return True

        def is_input_active(self) -> bool | None:
            if mic_active.is_set():
                mic_observed.set()
                return True
            return False

    class TimedSink(RecordingSink):
        def write(self, chunk: bytes) -> None:
            write_times.append(time.monotonic())
            super().write(chunk)

    def drive_mic() -> None:
        assert request_seen.wait(timeout=2.0)
        mic_active.set()
        assert mic_observed.wait(timeout=2.0)
        closed_at.append(time.monotonic())
        mic_active.clear()
        first_chunk_gate.set()

    driver = threading.Thread(target=drive_mic)
    driver.start()
    sink = TimedSink()
    try:
        code, doc, _ = invoke_cli(
            [
                "say",
                "--endpoint",
                fake_tts.url,
                "--mic-quiet-gap",
                "0.2",
                "Gate first chunk",
            ],
            home=tmp_path,
            sink_factory=lambda **_kwargs: sink,
            mic_probe=DynamicProbe(),
        )
    finally:
        first_chunk_gate.set()
        driver.join(timeout=2.0)
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["ok"] is True
    assert doc["waited_for_mic_ms"] >= 100
    assert "interrupted_by_mic" not in doc
    assert closed_at and write_times
    assert write_times[0] - closed_at[0] >= 0.2
    assert sink.finished is True


def test_say_afplay_gates_first_audio_before_finish(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    download_gate = threading.Event()
    fake_tts.state.chunk_gate = download_gate
    mic_active = threading.Event()
    mic_observed = threading.Event()
    chunk1_written = threading.Event()
    closed_at: list[float] = []

    class DynamicProbe:
        def is_supported(self) -> bool:
            return True

        def is_input_active(self) -> bool | None:
            if mic_active.is_set():
                mic_observed.set()
                return True
            return False

    class BufferingSink(RecordingSink):
        buffers_until_finish = True

        def __init__(self) -> None:
            super().__init__(name="afplay", on_write=lambda _chunk: chunk1_written.set())
            self.finish_at: float | None = None

        def finish(self) -> None:
            self.finish_at = time.monotonic()
            super().finish()

    def drive_mic() -> None:
        assert chunk1_written.wait(timeout=2.0)
        mic_active.set()
        assert mic_observed.wait(timeout=2.0)
        closed_at.append(time.monotonic())
        mic_active.clear()
        download_gate.set()

    driver = threading.Thread(target=drive_mic)
    driver.start()
    sink = BufferingSink()
    try:
        code, doc, _ = invoke_cli(
            [
                "say",
                "--endpoint",
                fake_tts.url,
                "--mic-quiet-gap",
                "0.2",
                "Gate afplay",
            ],
            home=tmp_path,
            sink_factory=lambda **_kwargs: sink,
            mic_probe=DynamicProbe(),
        )
    finally:
        download_gate.set()
        driver.join(timeout=2.0)
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["ok"] is True
    assert doc["waited_for_mic_ms"] >= 100
    assert closed_at and sink.finish_at is not None
    assert sink.finish_at - closed_at[0] >= 0.2
    assert sink.finished is True


def test_say_streaming_yield_wakes_stalled_persistent_http(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    gate = threading.Event()
    fake_tts.state.chunk_gate = gate
    fake_tts.state.chunks = [b"\x10\x20" * 32, b"\x30\x40" * 32]

    mic_active = threading.Event()
    chunk1_written = threading.Event()

    class DynamicProbe:
        def is_supported(self) -> bool:
            return True

        def is_input_active(self) -> bool | None:
            return mic_active.is_set()

    def on_write(_chunk: bytes) -> None:
        chunk1_written.set()
        mic_active.set()

    sink = RecordingSink(on_write=on_write)
    started = time.monotonic()
    try:
        code, doc, _ = invoke_cli(
            ["say", "--endpoint", fake_tts.url, "--timeout", "30", "Yield mid stream"],
            home=tmp_path,
            sink_factory=lambda **_kwargs: sink,
            mic_probe=DynamicProbe(),
        )
    finally:
        gate.set()
    elapsed = time.monotonic() - started
    assert elapsed < 3.0  # Woke promptly, did not wait for 30s timeout or 5s gate.
    assert code == 0
    assert chunk1_written.is_set()
    assert sink.aborted is True
    assert isinstance(doc, dict)
    assert doc["ok"] is True
    assert doc["mode"] == "play"
    assert doc["interrupted_by_mic"] is True
    assert doc["bytes"] == 64
    assert doc["ttfa_ms"] is not None


def test_say_streaming_yield_wakes_stalled_connection_close_http(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    gate = threading.Event()
    fake_tts.state.chunk_gate = gate
    fake_tts.state.speech_close_connection = True
    fake_tts.state.chunks = [b"\x10\x20" * 32, b"\x30\x40" * 32]

    mic_active = threading.Event()

    class DynamicProbe:
        def is_supported(self) -> bool:
            return True

        def is_input_active(self) -> bool | None:
            return mic_active.is_set()

    sink = RecordingSink(on_write=lambda _chunk: mic_active.set())
    started = time.monotonic()
    try:
        code, doc, _ = invoke_cli(
            ["say", "--endpoint", fake_tts.url, "--timeout", "30", "Yield on close"],
            home=tmp_path,
            sink_factory=lambda **_kwargs: sink,
            mic_probe=DynamicProbe(),
        )
    finally:
        gate.set()
    elapsed = time.monotonic() - started
    assert elapsed < 3.0
    assert code == 0
    assert sink.aborted is True
    assert isinstance(doc, dict)
    assert doc["ok"] is True
    assert doc["interrupted_by_mic"] is True
    assert doc["bytes"] == 64


def test_transport_stream_speech_wakes_https_socket_on_cancel(monkeypatch) -> None:
    """Verify retained socket shutdown wakes a blocked HTTPS/SSL read on cancellation."""
    client_sock, server_sock = socket.socketpair()
    chunk1_received = threading.Event()
    cancel_event = threading.Event()
    interrupt_cbs = []

    class FakeSSLResponse:
        status = 200
        length = None

        def __init__(self, sock: socket.socket) -> None:
            self._sock = sock
            self.fp = sock.makefile("rb")
            self._sent_first = False

        def read1(self, size: int) -> bytes:
            if not self._sent_first:
                self._sent_first = True
                return b"\x01\x02" * 16
            # Block on the real socket until shutdown(SHUT_RDWR) wakes it.
            return self._sock.recv(size)

        def close(self) -> None:
            self.fp.close()

    class FakeHTTPSConnection:
        def __init__(self, sock: socket.socket) -> None:
            self.sock: socket.socket | None = sock
            self._resp: FakeSSLResponse | None = None

        def request(self, *_args, **_kwargs) -> None:
            return None

        def getresponse(self) -> FakeSSLResponse:
            assert self.sock is not None
            resp = FakeSSLResponse(self.sock)
            # Mimic CPython clearing conn.sock when response.will_close is True.
            self.sock = None
            self._resp = resp
            return resp

        def close(self) -> None:
            client_sock.close()

    monkeypatch.setattr(
        "tts_axi.transport._open_connection",
        lambda *_args, **_kwargs: FakeHTTPSConnection(client_sock),
    )

    def on_chunk(_data: bytes) -> None:
        chunk1_received.set()

    def trigger_cancel() -> None:
        assert chunk1_received.wait(timeout=2.0)
        cancel_event.set()
        for fn in interrupt_cbs:
            fn()

    t = threading.Thread(target=trigger_cancel)
    t.start()
    try:
        endpoint = Endpoint(
            base_url="https://tts.example",
            speech_path="/v1/audio/speech",
            scheme="https",
            host="tts.example",
            port=443,
            base_path="",
            source="flag",
        )
        req = SpeechRequest(text="hi", model="tts-1", voice="alloy", response_format="pcm")
        stats = transport.stream_speech(
            endpoint,
            req,
            api_key=None,
            timeout=30.0,
            on_chunk=on_chunk,
            cancel_event=cancel_event,
            on_interrupt_ready=interrupt_cbs.append,
        )
    finally:
        server_sock.close()
        t.join(timeout=2.0)

    assert stats.cancelled is True
    assert stats.total_bytes == 32
    assert stats.ttfa_ms is not None


def test_say_drain_yield_toon_outcome(fake_tts: FakeTTSServer, tmp_path: Path) -> None:
    mic_active = threading.Event()
    finish_entered = threading.Event()
    aborted_event = threading.Event()

    class BlockingDrainSink(RecordingSink):
        def finish(self) -> None:
            finish_entered.set()
            mic_active.set()
            aborted_event.wait(timeout=2.0)

        def abort(self) -> None:
            super().abort()
            aborted_event.set()

    class DynamicProbe:
        def is_supported(self) -> bool:
            return True

        def is_input_active(self) -> bool | None:
            return mic_active.is_set()

    sink = BlockingDrainSink()
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "Yield during drain"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
        mic_probe=DynamicProbe(),
    )
    assert code == 0
    assert finish_entered.is_set()
    assert sink.aborted is True
    assert isinstance(doc, dict)
    assert doc["ok"] is True
    assert doc["interrupted_by_mic"] is True
    assert doc["bytes"] == sum(len(c) for c in fake_tts.state.chunks)


def test_say_no_mic_courtesy_and_output_file_skip_probe(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    probe_flag = FakeMicProbe(supported=True, active=True)
    sink = RecordingSink()
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "--no-mic-courtesy", "Speak now"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
        mic_probe=probe_flag,
    )
    assert code == 0
    assert isinstance(doc, dict)
    assert doc["ok"] is True
    assert probe_flag.active_calls == 0

    probe_file = FakeMicProbe(supported=True, active=True)
    out_file = tmp_path / "out.mp3"
    code2, doc2, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "--output", str(out_file), "Save now"],
        home=tmp_path,
        mic_probe=probe_file,
    )
    assert code2 == 0
    assert isinstance(doc2, dict)
    assert doc2["mode"] == "file"
    assert probe_file.active_calls == 0
    assert probe_file.supported_calls == 0


def test_say_unrelated_server_error_not_relabeled_as_mic_yield(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    fake_tts.state.speech_status = 500
    sink = RecordingSink()
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "Server fails"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
        mic_probe=FakeMicProbe(supported=True, active=False),
    )
    assert code == 1
    assert isinstance(doc, dict)
    assert "HTTP 500" in doc["error"]
    assert "interrupted_by_mic" not in doc


def test_say_non_courtesy_finish_interrupt_aborts_sink(
    fake_tts: FakeTTSServer, tmp_path: Path
) -> None:
    class InterruptingSink(RecordingSink):
        def finish(self) -> None:
            raise KeyboardInterrupt()

    sink = InterruptingSink()
    code, doc, _ = invoke_cli(
        ["say", "--endpoint", fake_tts.url, "--no-mic-courtesy", "Interrupt finish"],
        home=tmp_path,
        sink_factory=lambda **_kwargs: sink,
    )
    assert code == 1
    assert isinstance(doc, dict)
    assert "Interrupted during speech playback" in doc["error"]
    assert sink.aborted is True

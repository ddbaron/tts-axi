"""Streaming OpenAI-compatible /v1/audio/speech HTTP client and health probe."""

from __future__ import annotations

import http.client
import json
import socket
import ssl
import threading
import time
from collections.abc import Callable
from typing import Any

from ._version import VERSION
from .contracts import (
    MAX_ERROR_BODY_BYTES,
    PROG,
    Endpoint,
    SecretValue,
    SpeechRequest,
    StreamStats,
    failure,
)

_CHUNK_SIZE = 4096


def _open_connection(endpoint: Endpoint, timeout: float) -> http.client.HTTPConnection:
    if endpoint.scheme == "https":
        context = ssl.create_default_context()
        return http.client.HTTPSConnection(
            endpoint.host,
            endpoint.port,
            timeout=timeout,
            context=context,
        )
    return http.client.HTTPConnection(
        endpoint.host,
        endpoint.port,
        timeout=timeout,
    )


def _extract_error_detail(raw: bytes) -> str:
    text = raw.decode("utf-8", "replace").strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
    except ValueError:
        return text
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str):
            return err["message"].strip()
        if isinstance(err, str):
            return err.strip()
        detail = parsed.get("detail")
        if isinstance(detail, dict):
            nested_msg = detail.get("message")
            if isinstance(nested_msg, str) and nested_msg.strip():
                return nested_msg.strip()
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(detail, list):
            for item in detail:
                if isinstance(item, dict):
                    item_msg = item.get("msg")
                    if isinstance(item_msg, str) and item_msg.strip():
                        return item_msg.strip()
                    item_message = item.get("message")
                    if isinstance(item_message, str) and item_message.strip():
                        return item_message.strip()
                elif isinstance(item, str) and item.strip():
                    return item.strip()
        msg = parsed.get("message")
        if isinstance(msg, str):
            return msg.strip()
    return text


def _translate_network_error(exc: Exception, endpoint: Endpoint) -> Exception:
    if isinstance(exc, ssl.SSLError):
        detail = getattr(exc, "reason", None) or exc
        return failure(
            f"TLS error connecting to {endpoint.base_url}: {detail}.",
            f"Verify the certificate for {endpoint.base_url} or check {PROG} doctor.",
        )
    if isinstance(exc, socket.timeout | TimeoutError):
        return failure(
            f"TTS server at {endpoint.base_url} timed out.",
            f"Check server health with {PROG} doctor or increase --timeout.",
        )
    if isinstance(exc, socket.gaierror):
        return failure(
            f"Could not resolve TTS server host '{endpoint.host}'.",
            f"Check the hostname in your endpoint URL with {PROG} config.",
        )
    if isinstance(exc, ConnectionRefusedError):
        return failure(
            f"TTS server at {endpoint.base_url} refused the connection.",
            f"Verify the TTS service is running and reachable, then run {PROG} doctor.",
        )
    if isinstance(exc, http.client.HTTPException | OSError):
        return failure(
            f"Could not reach TTS server at {endpoint.base_url}: {exc}.",
            f"Check network connectivity and run {PROG} doctor.",
        )
    return failure(
        f"Unexpected transport error talking to {endpoint.base_url}.",
        f"Run {PROG} doctor to inspect endpoint connectivity.",
    )


def _read_chunk(response: http.client.HTTPResponse, size: int = _CHUNK_SIZE) -> bytes:
    read1 = getattr(response, "read1", None)
    if callable(read1):
        data = read1(size)
        if isinstance(data, bytes):
            return data
    return response.read(size)


def _shutdown_socket(sock: Any) -> None:
    shutdown = getattr(sock, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def stream_speech(
    endpoint: Endpoint,
    request: SpeechRequest,
    *,
    api_key: SecretValue | None,
    timeout: float,
    on_chunk: Callable[[bytes], None],
    cancel_event: threading.Event | None = None,
    on_interrupt_ready: Callable[[Callable[[], None]], None] | None = None,
) -> StreamStats:
    """POST to /v1/audio/speech and stream audio chunks to ``on_chunk`` as they arrive."""
    body = json.dumps(request.to_payload()).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "audio/*",
        "User-Agent": f"{PROG}/{VERSION}",
    }
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key.value}"

    started = time.monotonic()
    conn = _open_connection(endpoint, timeout=timeout)
    response: http.client.HTTPResponse | None = None

    sock_lock = threading.Lock()
    active_sock: Any = None
    interrupted = False

    def _register_sock(sock: Any) -> None:
        nonlocal active_sock
        if sock is None:
            return
        with sock_lock:
            active_sock = sock
            should_shutdown = interrupted
        if should_shutdown:
            _shutdown_socket(sock)

    def _interrupt() -> None:
        nonlocal interrupted
        with sock_lock:
            interrupted = True
            sock = active_sock
        if sock is not None:
            _shutdown_socket(sock)

    if on_interrupt_ready is not None:
        on_interrupt_ready(_interrupt)

    try:
        try:
            conn.request("POST", endpoint.speech_path, body=body, headers=headers)
            # Retain the active socket before getresponse(), because CPython clears
            # conn.sock when response.will_close is True (e.g. Connection: close / HTTP/1.0).
            _register_sock(getattr(conn, "sock", None))
            response = conn.getresponse()
            resp_sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
            if resp_sock is not None:
                _register_sock(resp_sock)
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                total_ms = max(0, int(round((time.monotonic() - started) * 1000)))
                return StreamStats(total_bytes=0, ttfa_ms=None, total_ms=total_ms, cancelled=True)
            raise _translate_network_error(exc, endpoint) from None

        if response.status != 200:
            try:
                error_body = response.read(MAX_ERROR_BODY_BYTES)
            except Exception:
                error_body = b""
            body_complete = getattr(response, "length", None) in (None, 0)
            detail = (
                ""
                if len(error_body) >= MAX_ERROR_BODY_BYTES or not body_complete
                else _extract_error_detail(error_body)
            )
            suffix = f": {detail}" if detail else ""
            if response.status in (401, 403):
                raise failure(
                    f"TTS server at {endpoint.base_url} rejected authentication "
                    f"(HTTP {response.status}){suffix}.",
                    f"Configure a valid API key with {PROG} config --api-key-stdin "
                    "or TTS_AXI_API_KEY.",
                )
            raise failure(
                f"TTS server at {endpoint.base_url} returned HTTP {response.status}{suffix}.",
                f"Check --model, --voice, and server logs, or run {PROG} doctor.",
            )

        total_bytes = 0
        ttfa_ms: int | None = None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                break
            try:
                chunk = _read_chunk(response, _CHUNK_SIZE)
            except Exception as exc:
                if cancel_event is not None and cancel_event.is_set():
                    break
                raise _translate_network_error(exc, endpoint) from None
            if not chunk:
                break
            if cancel_event is not None and cancel_event.is_set():
                break
            if ttfa_ms is None:
                ttfa_ms = max(0, int(round((time.monotonic() - started) * 1000)))
            total_bytes += len(chunk)
            on_chunk(chunk)

        if cancel_event is not None and cancel_event.is_set():
            total_ms = max(0, int(round((time.monotonic() - started) * 1000)))
            return StreamStats(
                total_bytes=total_bytes,
                ttfa_ms=ttfa_ms,
                total_ms=total_ms,
                cancelled=True,
            )

        remaining = getattr(response, "length", None)
        if remaining not in (None, 0):
            raise failure(
                f"TTS server at {endpoint.base_url} returned an incomplete audio response.",
                f"Check network connectivity and retry, or run {PROG} doctor "
                "to inspect the server and any proxies.",
            )

        if total_bytes == 0:
            raise failure(
                f"TTS server at {endpoint.base_url} returned an empty audio response.",
                f"Verify the server supports format '{request.response_format}' "
                f"and voice '{request.voice}'.",
            )

        total_ms = max(0, int(round((time.monotonic() - started) * 1000)))
        return StreamStats(
            total_bytes=total_bytes,
            ttfa_ms=ttfa_ms if ttfa_ms is not None else total_ms,
            total_ms=total_ms,
        )
    finally:
        with sock_lock:
            active_sock = None
        if response is not None:
            try:
                response.close()
            except Exception:
                pass
        conn.close()


def probe_endpoint(
    endpoint: Endpoint,
    *,
    api_key: SecretValue | None,
    timeout: float,
) -> tuple[bool, str]:
    """Check whether the TTS server is reachable without synthesizing audio."""
    headers = {"User-Agent": f"{PROG}/{VERSION}"}
    if api_key is not None:
        headers["Authorization"] = f"Bearer {api_key.value}"

    probe_paths = (
        f"{endpoint.base_path}/health",
        f"{endpoint.base_path}/v1/models",
    )
    last_detail = ""
    for path in probe_paths:
        conn = _open_connection(endpoint, timeout=timeout)
        try:
            conn.request("GET", path, headers=headers)
            response = conn.getresponse()
            response.read(MAX_ERROR_BODY_BYTES)
            status = response.status
        except Exception as exc:
            translated = _translate_network_error(exc, endpoint)
            return False, str(translated)
        finally:
            conn.close()

        if 200 <= status < 300:
            return True, f"GET {path} returned HTTP {status}"
        if status in (401, 403):
            return False, f"GET {path} returned HTTP {status} (authentication required)"
        if status in (404, 405):
            last_detail = f"GET {path} returned HTTP {status}"
            continue
        return False, f"GET {path} returned HTTP {status}"

    # Server responded over HTTP even though neither /health nor /v1/models existed.
    return True, f"server reachable ({last_detail})"

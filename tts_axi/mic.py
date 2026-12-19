"""macOS CoreAudio HAL microphone-activity probe and courtesy wait/watch policy."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from collections.abc import Callable
from typing import Any, Protocol

from .contracts import MIC_POLL_INTERVAL_SECONDS

COREAUDIO_HAL_FRAMEWORK = "/System/Library/Frameworks/CoreAudio.framework/CoreAudio"

_K_AUDIO_OBJECT_SYSTEM_OBJECT = 1
_K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL = int.from_bytes(b"glob", "big")
_K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN = 0
_K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST = int.from_bytes(b"prs#", "big")
_K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT = int.from_bytes(b"piri", "big")
_K_AUDIO_HARDWARE_BAD_OBJECT_ERROR = int.from_bytes(b"!obj", "big")
_K_AUDIO_HARDWARE_UNKNOWN_PROPERTY_ERROR = int.from_bytes(b"who?", "big")


class _AudioObjectPropertyAddress(ctypes.Structure):
    _fields_ = [
        ("mSelector", ctypes.c_uint32),
        ("mScope", ctypes.c_uint32),
        ("mElement", ctypes.c_uint32),
    ]


def _global_address(selector: int) -> _AudioObjectPropertyAddress:
    return _AudioObjectPropertyAddress(
        mSelector=selector,
        mScope=_K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
        mElement=_K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
    )


class MicProbe(Protocol):
    """Directional input-capture probe interface."""

    def is_supported(self) -> bool: ...
    def is_input_active(self) -> bool | None: ...


class CoreAudioMicProbe:
    """Read-only macOS CoreAudio HAL probe using process object input-running queries."""

    def __init__(
        self,
        *,
        platform: str | None = None,
        loader: Callable[[str], Any] | None = None,
    ) -> None:
        self._platform = sys.platform if platform is None else platform
        self._loader = ctypes.CDLL if loader is None else loader
        self._lib_loaded = False
        self._lib: Any = None

    def _get_lib(self) -> Any:
        if self._platform != "darwin":
            return None
        if not self._lib_loaded:
            self._lib_loaded = True
            try:
                lib = self._loader(COREAUDIO_HAL_FRAMEWORK)
            except OSError:
                self._lib = None
                return None
            if isinstance(lib, ctypes.CDLL):
                self._bind_symbols(lib)
            self._lib = lib
        return self._lib

    @staticmethod
    def _bind_symbols(lib: ctypes.CDLL) -> None:
        addr_ptr = ctypes.POINTER(_AudioObjectPropertyAddress)
        lib.AudioObjectHasProperty.argtypes = [ctypes.c_uint32, addr_ptr]
        lib.AudioObjectHasProperty.restype = ctypes.c_uint8
        lib.AudioObjectGetPropertyDataSize.argtypes = [
            ctypes.c_uint32,
            addr_ptr,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.AudioObjectGetPropertyDataSize.restype = ctypes.c_int32
        lib.AudioObjectGetPropertyData.argtypes = [
            ctypes.c_uint32,
            addr_ptr,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_void_p,
        ]
        lib.AudioObjectGetPropertyData.restype = ctypes.c_int32

    def _enumerate_process_objects(self, lib: Any) -> list[int] | None:
        addr = _global_address(_K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST)
        size = ctypes.c_uint32(0)
        status = lib.AudioObjectGetPropertyDataSize(
            _K_AUDIO_OBJECT_SYSTEM_OBJECT,
            ctypes.byref(addr),
            0,
            None,
            ctypes.byref(size),
        )
        if status != 0:
            return None
        count = size.value // ctypes.sizeof(ctypes.c_uint32)
        if count == 0:
            return []
        buf = (ctypes.c_uint32 * count)()
        actual_size = ctypes.c_uint32(size.value)
        status = lib.AudioObjectGetPropertyData(
            _K_AUDIO_OBJECT_SYSTEM_OBJECT,
            ctypes.byref(addr),
            0,
            None,
            ctypes.byref(actual_size),
            buf,
        )
        if status != 0:
            return None
        actual_count = min(count, actual_size.value // ctypes.sizeof(ctypes.c_uint32))
        return [int(buf[i]) for i in range(actual_count)]

    def is_supported(self) -> bool:
        """Return whether directional CoreAudio HAL input detection is supported."""
        lib = self._get_lib()
        if lib is None:
            return False
        prs_addr = _global_address(_K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST)
        if not lib.AudioObjectHasProperty(_K_AUDIO_OBJECT_SYSTEM_OBJECT, ctypes.byref(prs_addr)):
            return False

        # 'prs#' is a prerequisite; if live process objects establish that 'piri'
        # is unsupported, report capability unavailable. Empty lists or transient
        # read errors do not establish lack of capability.
        process_ids = self._enumerate_process_objects(lib)
        if not process_ids:
            return True

        piri_addr = _global_address(_K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT)
        unsupported_live = 0
        for obj_id in process_ids:
            if lib.AudioObjectHasProperty(obj_id, ctypes.byref(piri_addr)):
                return True
            running = ctypes.c_uint32(0)
            out_size = ctypes.c_uint32(ctypes.sizeof(running))
            status = lib.AudioObjectGetPropertyData(
                obj_id,
                ctypes.byref(piri_addr),
                0,
                None,
                ctypes.byref(out_size),
                ctypes.byref(running),
            )
            if status == 0:
                return True
            if status == _K_AUDIO_HARDWARE_BAD_OBJECT_ERROR:
                continue
            if status == _K_AUDIO_HARDWARE_UNKNOWN_PROPERTY_ERROR:
                unsupported_live += 1
        return unsupported_live == 0

    def is_input_active(self) -> bool | None:
        """Return True if any process has active input capture, False if clear, None if unknown."""
        lib = self._get_lib()
        if lib is None:
            return None
        prs_addr = _global_address(_K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST)
        if not lib.AudioObjectHasProperty(_K_AUDIO_OBJECT_SYSTEM_OBJECT, ctypes.byref(prs_addr)):
            return None

        process_ids = self._enumerate_process_objects(lib)
        if process_ids is None:
            return None
        if not process_ids:
            return False

        piri_addr = _global_address(_K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT)
        incomplete = False
        for obj_id in process_ids:
            running = ctypes.c_uint32(0)
            out_size = ctypes.c_uint32(ctypes.sizeof(running))
            status = lib.AudioObjectGetPropertyData(
                obj_id,
                ctypes.byref(piri_addr),
                0,
                None,
                ctypes.byref(out_size),
                ctypes.byref(running),
            )
            if status == 0:
                if running.value != 0:
                    return True
                continue
            if status == _K_AUDIO_HARDWARE_BAD_OBJECT_ERROR:
                continue
            incomplete = True
        return None if incomplete else False


def default_mic_probe() -> CoreAudioMicProbe:
    return CoreAudioMicProbe()


class QuietGapState:
    """Tracks quiet-gap progress from ordered probe observations."""

    def __init__(self, *, max_consecutive_unknowns: int = 3) -> None:
        self._max_consecutive_unknowns = max_consecutive_unknowns
        self._activity_seen = False
        self._idle_since: float | None = None
        self._unknown_streak = 0

    def observe(self, state: bool | None, now: float) -> None:
        if state is True:
            self._activity_seen = True
            self._idle_since = None
            self._unknown_streak = 0
            return
        if state is False:
            self._unknown_streak = 0
            if self._activity_seen and self._idle_since is None:
                self._idle_since = now
            return
        self._unknown_streak += 1
        self._idle_since = None

    def is_ready(self, now: float, quiet_gap: float) -> bool:
        if not self._activity_seen:
            return True
        if self._unknown_streak >= self._max_consecutive_unknowns:
            return True
        if self._idle_since is None:
            return False
        if quiet_gap <= 0:
            return True
        return now - self._idle_since >= quiet_gap


class MicWatcher:
    """Background input-capture watcher with continuous quiet-gap tracking."""

    def __init__(
        self,
        probe: Callable[[], bool | None],
        *,
        on_trigger: Callable[[], None],
        cancel_event: threading.Event,
        poll_interval: float = MIC_POLL_INTERVAL_SECONDS,
        armed: bool = True,
        max_consecutive_unknowns: int = 3,
    ) -> None:
        self._probe = probe
        self._on_trigger = on_trigger
        self._cancel_event = cancel_event
        self._poll_interval = poll_interval
        self._lock = threading.Condition()
        self._probe_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._armed = armed
        self._triggered = False
        self._completed = False
        self._thread: threading.Thread | None = None
        self._quiet = QuietGapState(max_consecutive_unknowns=max_consecutive_unknowns)

    @property
    def triggered(self) -> bool:
        with self._lock:
            return self._triggered

    def start(self) -> None:
        with self._lock:
            if self._thread is not None or self._completed or self._triggered:
                return
            thread = threading.Thread(
                target=self._run,
                name="tts-axi-mic-watcher",
                daemon=True,
            )
            self._thread = thread
            thread.start()

    def arm(self) -> None:
        with self._lock:
            self._armed = True

    def wait_for_quiet_gap(self, *, quiet_gap: float) -> int:
        wait_start = time.monotonic()
        self._observe()
        with self._lock:
            while True:
                now = time.monotonic()
                if self._quiet.is_ready(now, quiet_gap):
                    return max(0, int(round((now - wait_start) * 1000)))
                self._lock.wait()

    def mark_completed(self) -> bool:
        """Mark playback naturally completed. Returns False if a yield already won."""
        with self._lock:
            if self._triggered:
                return False
            self._completed = True
            self._stop_event.set()
            self._lock.notify_all()
            return True

    def stop(self) -> None:
        """Idempotently stop and join the watcher thread."""
        self._stop_event.set()
        with self._lock:
            self._lock.notify_all()
            thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)

    def _observe(self) -> bool:
        with self._probe_lock:
            try:
                state = self._probe()
            except Exception:
                state = None
            now = time.monotonic()
            with self._lock:
                self._quiet.observe(state, now)
                triggered_now = False
                if (
                    state is True
                    and self._armed
                    and not self._completed
                    and not self._triggered
                    and not self._stop_event.is_set()
                ):
                    self._triggered = True
                    self._cancel_event.set()
                    triggered_now = True
                self._lock.notify_all()
        if triggered_now:
            self._on_trigger()
        return triggered_now

    def _run(self) -> None:
        while not self._stop_event.wait(self._poll_interval):
            with self._lock:
                if self._completed or self._triggered:
                    return
            if self._observe():
                return

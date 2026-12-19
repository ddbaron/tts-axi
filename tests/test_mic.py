"""Offline tests for CoreAudio HAL mic probing, quiet-gap policy, and watcher races."""

from __future__ import annotations

import ctypes
import threading
import time
from typing import Any

from tts_axi.mic import CoreAudioMicProbe, MicWatcher, QuietGapState


class _FakeSymbol:
    def __init__(self, fn: Any) -> None:
        self._fn = fn
        self.argtypes: Any = None
        self.restype: Any = None
        self.calls: list[tuple[Any, ...]] = []

    def __call__(self, *args: Any) -> Any:
        self.calls.append(args)
        return self._fn(*args)


class FakeCoreAudioHAL(ctypes.CDLL):
    """In-memory fake conforming to the CoreAudio AudioHardware.h ABI."""

    SYSTEM_OBJECT = 1
    SCOPE_GLOBAL = int.from_bytes(b"glob", "big")
    ELEMENT_MAIN = 0
    PROCESS_OBJECT_LIST = int.from_bytes(b"prs#", "big")
    IS_RUNNING_INPUT = int.from_bytes(b"piri", "big")
    BAD_OBJECT_ERROR = int.from_bytes(b"!obj", "big")
    UNKNOWN_PROPERTY_ERROR = int.from_bytes(b"who?", "big")

    def __init__(
        self,
        *,
        has_prs: bool = True,
        process_ids: list[int] | None = None,
        prs_size_status: int = 0,
        prs_data_status: int = 0,
        piri_supported: dict[int, bool] | None = None,
        piri_results: dict[int, tuple[int, int]] | None = None,
    ) -> None:
        self.has_prs = has_prs
        self.process_ids = [] if process_ids is None else list(process_ids)
        self.prs_size_status = prs_size_status
        self.prs_data_status = prs_data_status
        self.piri_supported = {} if piri_supported is None else dict(piri_supported)
        self.piri_results = {} if piri_results is None else dict(piri_results)
        self.AudioObjectHasProperty = _FakeSymbol(self._has_property)
        self.AudioObjectGetPropertyDataSize = _FakeSymbol(self._get_property_data_size)
        self.AudioObjectGetPropertyData = _FakeSymbol(self._get_property_data)

    @classmethod
    def _address(cls, addr_ptr: Any) -> Any:
        addr = addr_ptr._obj
        assert int(addr.mScope) == cls.SCOPE_GLOBAL
        assert int(addr.mElement) == cls.ELEMENT_MAIN
        return addr

    def _has_property(self, obj_id: int, addr_ptr: Any) -> int:
        addr = self._address(addr_ptr)
        selector = int(addr.mSelector)
        if selector == self.PROCESS_OBJECT_LIST:
            assert obj_id == self.SYSTEM_OBJECT
            return 1 if self.has_prs else 0
        if selector == self.IS_RUNNING_INPUT:
            assert obj_id in self.process_ids
            if obj_id in self.piri_supported:
                return 1 if self.piri_supported[obj_id] else 0
            status, _ = self.piri_results.get(obj_id, (0, 0))
            return 1 if status == 0 else 0
        raise AssertionError(f"Unexpected CoreAudio property selector: {selector!r}")

    def _get_property_data_size(
        self,
        obj_id: int,
        addr_ptr: Any,
        qual_size: int,
        qual: Any,
        out_size_ptr: Any,
    ) -> int:
        addr = self._address(addr_ptr)
        assert int(addr.mSelector) == self.PROCESS_OBJECT_LIST
        assert obj_id == self.SYSTEM_OBJECT
        assert qual_size == 0
        assert qual is None
        if self.prs_size_status != 0:
            return self.prs_size_status
        out_size_ptr._obj.value = len(self.process_ids) * ctypes.sizeof(ctypes.c_uint32)
        return 0

    def _get_property_data(
        self,
        obj_id: int,
        addr_ptr: Any,
        qual_size: int,
        qual: Any,
        io_size_ptr: Any,
        out_data: Any,
    ) -> int:
        addr = self._address(addr_ptr)
        selector = int(addr.mSelector)
        assert qual_size == 0
        assert qual is None
        if selector == self.PROCESS_OBJECT_LIST:
            assert obj_id == self.SYSTEM_OBJECT
            if self.prs_data_status != 0:
                return self.prs_data_status
            for idx, pid_obj in enumerate(self.process_ids):
                out_data[idx] = pid_obj
            io_size_ptr._obj.value = len(self.process_ids) * ctypes.sizeof(ctypes.c_uint32)
            return 0
        if selector == self.IS_RUNNING_INPUT:
            assert obj_id in self.process_ids
            status, value = self.piri_results.get(obj_id, (0, 0))
            if status == 0:
                out_data._obj.value = value
            return status
        raise AssertionError(f"Unexpected CoreAudio property selector: {selector!r}")


def test_hal_binds_coreaudio_property_abi_and_boundary_arguments() -> None:
    hal = FakeCoreAudioHAL(process_ids=[101])
    probe = CoreAudioMicProbe(platform="darwin", loader=lambda _path: hal)
    assert probe.is_supported() is True
    assert probe.is_input_active() is False

    has = hal.AudioObjectHasProperty
    size = hal.AudioObjectGetPropertyDataSize
    data = hal.AudioObjectGetPropertyData
    assert has.argtypes is not None
    assert size.argtypes is not None
    assert data.argtypes is not None
    assert has.restype is ctypes.c_uint8
    assert size.restype is ctypes.c_int32
    assert data.restype is ctypes.c_int32
    assert len(has.argtypes) == 2
    assert has.argtypes[0] is ctypes.c_uint32
    addr_type = has.argtypes[1]
    address_struct = addr_type._type_
    assert issubclass(address_struct, ctypes.Structure)
    assert [name for name, _ in address_struct._fields_] == [
        "mSelector",
        "mScope",
        "mElement",
    ]
    assert all(field_type is ctypes.c_uint32 for _, field_type in address_struct._fields_)
    assert size.argtypes == [
        ctypes.c_uint32,
        addr_type,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    assert data.argtypes == [
        ctypes.c_uint32,
        addr_type,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_void_p,
    ]
    first_obj, first_addr = has.calls[0]
    assert first_obj == FakeCoreAudioHAL.SYSTEM_OBJECT
    assert int(first_addr._obj.mSelector) == FakeCoreAudioHAL.PROCESS_OBJECT_LIST
    piri_objs = [
        obj
        for obj, addr in has.calls
        if int(addr._obj.mSelector) == FakeCoreAudioHAL.IS_RUNNING_INPUT
    ]
    assert piri_objs == [101]


def test_hal_non_macos_unsupported_without_loading() -> None:
    loaded = False

    def fail_loader(_path: str) -> Any:
        nonlocal loaded
        loaded = True
        raise AssertionError("loader should not be called on non-macOS")

    probe = CoreAudioMicProbe(platform="linux", loader=fail_loader)
    assert probe.is_supported() is False
    assert probe.is_input_active() is None
    assert loaded is False


def test_hal_missing_framework_fails_open() -> None:
    def missing_loader(_path: str) -> Any:
        raise OSError("CoreAudio not found")

    probe = CoreAudioMicProbe(platform="darwin", loader=missing_loader)
    assert probe.is_supported() is False
    assert probe.is_input_active() is None


def test_hal_missing_prs_property_reports_unsupported() -> None:
    hal = FakeCoreAudioHAL(has_prs=False)
    probe = CoreAudioMicProbe(platform="darwin", loader=lambda _p: hal)
    assert probe.is_supported() is False
    assert probe.is_input_active() is None


def test_hal_output_only_duplex_client_reports_clear() -> None:
    # A duplex output-only client (such as tts-axi playing on AirPods/USB) has piri == 0.
    hal = FakeCoreAudioHAL(
        process_ids=[101, 102],
        piri_results={101: (0, 0), 102: (0, 0)},
    )
    probe = CoreAudioMicProbe(platform="darwin", loader=lambda _p: hal)
    assert probe.is_supported() is True
    assert probe.is_input_active() is False


def test_hal_active_input_process_reports_active() -> None:
    hal = FakeCoreAudioHAL(
        process_ids=[101, 202],
        piri_results={101: (0, 0), 202: (0, 1)},
    )
    probe = CoreAudioMicProbe(platform="darwin", loader=lambda _p: hal)
    assert probe.is_supported() is True
    assert probe.is_input_active() is True


def test_hal_disappearing_process_is_skipped() -> None:
    hal = FakeCoreAudioHAL(
        process_ids=[101, 202],
        piri_results={
            101: (FakeCoreAudioHAL.BAD_OBJECT_ERROR, 0),
            202: (0, 0),
        },
    )
    probe = CoreAudioMicProbe(platform="darwin", loader=lambda _p: hal)
    assert probe.is_input_active() is False

    hal.piri_results[202] = (0, 1)
    assert probe.is_input_active() is True


def test_hal_read_error_returns_unknown_unless_active_confirmed() -> None:
    hal = FakeCoreAudioHAL(
        process_ids=[101, 202],
        piri_results={101: (-50, 0), 202: (0, 0)},
    )
    probe = CoreAudioMicProbe(platform="darwin", loader=lambda _p: hal)
    assert probe.is_input_active() is None

    # Any confirmed active input wins over an incomplete read on another process.
    hal.piri_results[202] = (0, 1)
    assert probe.is_input_active() is True


def test_hal_piri_unsupported_on_live_processes_reports_unavailable() -> None:
    hal = FakeCoreAudioHAL(
        process_ids=[101, 102],
        piri_supported={101: False, 102: False},
        piri_results={
            101: (FakeCoreAudioHAL.UNKNOWN_PROPERTY_ERROR, 0),
            102: (FakeCoreAudioHAL.UNKNOWN_PROPERTY_ERROR, 0),
        },
    )
    probe = CoreAudioMicProbe(platform="darwin", loader=lambda _p: hal)
    assert probe.is_supported() is False
    assert probe.is_input_active() is None


def test_hal_empty_client_list_or_transient_enum_error_keeps_supported() -> None:
    hal_empty = FakeCoreAudioHAL(process_ids=[])
    probe_empty = CoreAudioMicProbe(platform="darwin", loader=lambda _p: hal_empty)
    assert probe_empty.is_supported() is True
    assert probe_empty.is_input_active() is False

    hal_err = FakeCoreAudioHAL(prs_size_status=-50)
    probe_err = CoreAudioMicProbe(platform="darwin", loader=lambda _p: hal_err)
    assert probe_err.is_supported() is True
    assert probe_err.is_input_active() is None


def test_quiet_gap_state_initial_clear_or_unknown_is_ready() -> None:
    state = QuietGapState()
    assert state.is_ready(0.0, 1.5)
    state.observe(False, 0.0)
    assert state.is_ready(0.0, 1.5)
    state.observe(None, 0.5)
    assert state.is_ready(0.5, 1.5)


def test_quiet_gap_state_waits_after_last_activity_until_quiet_gap() -> None:
    state = QuietGapState()
    state.observe(True, 10.0)
    assert state.is_ready(10.0, 1.5) is False
    state.observe(False, 10.5)
    assert state.is_ready(11.0, 1.5) is False
    assert state.is_ready(11.999, 1.5) is False
    assert state.is_ready(12.0, 1.5) is True


def test_quiet_gap_state_resets_on_reopen() -> None:
    state = QuietGapState()
    state.observe(True, 0.0)
    state.observe(False, 0.5)
    assert state.is_ready(1.5, 1.5) is False
    state.observe(True, 1.5)
    assert state.is_ready(2.0, 1.5) is False
    state.observe(False, 2.0)
    assert state.is_ready(3.4, 1.5) is False
    assert state.is_ready(3.5, 1.5) is True


def test_quiet_gap_state_zero_gap_releases_on_first_idle_sample() -> None:
    state = QuietGapState()
    state.observe(True, 0.0)
    assert state.is_ready(0.0, 0.0) is False
    state.observe(False, 0.1)
    assert state.is_ready(0.1, 0.0) is True


def test_quiet_gap_state_unknowns_reset_gap_and_fail_open_when_sustained() -> None:
    state = QuietGapState()
    state.observe(True, 0.0)
    state.observe(False, 0.5)
    state.observe(None, 1.0)
    assert state.is_ready(2.5, 1.5) is False
    state.observe(False, 2.0)
    assert state.is_ready(3.0, 1.5) is False
    state.observe(None, 3.1)
    state.observe(None, 3.2)
    assert state.is_ready(3.3, 1.5) is False
    state.observe(None, 3.3)
    assert state.is_ready(3.3, 1.5) is True


def test_watcher_tracks_activity_between_quiet_gap_waits() -> None:
    active = threading.Event()
    observed_active = threading.Event()

    def probe() -> bool:
        if active.is_set():
            observed_active.set()
            return True
        return False

    watcher = MicWatcher(
        probe,
        on_trigger=lambda: None,
        cancel_event=threading.Event(),
        poll_interval=0.01,
        armed=False,
    )
    watcher.start()
    try:
        assert watcher.wait_for_quiet_gap(quiet_gap=0.1) == 0
        active.set()
        assert observed_active.wait(timeout=2.0)
        closed_before = time.monotonic()
        active.clear()
        waited = watcher.wait_for_quiet_gap(quiet_gap=0.15)
        assert time.monotonic() - closed_before >= 0.15
        assert waited >= 100
    finally:
        watcher.stop()


def test_watcher_publishes_cancel_before_trigger_and_ignores_unknowns() -> None:
    cancel_event = threading.Event()
    triggered_event = threading.Event()
    cancel_seen_in_callback: list[bool] = []
    samples = iter([None, False, True])

    def probe() -> bool | None:
        return next(samples, True)

    def on_trigger() -> None:
        cancel_seen_in_callback.append(cancel_event.is_set())
        triggered_event.set()

    watcher = MicWatcher(
        probe,
        on_trigger=on_trigger,
        cancel_event=cancel_event,
        poll_interval=0.005,
    )
    watcher.start()
    try:
        assert triggered_event.wait(timeout=2.0)
        assert cancel_seen_in_callback == [True]
        assert watcher.triggered is True
        assert watcher.mark_completed() is False
    finally:
        watcher.stop()
        watcher.stop()  # idempotent


def test_watcher_natural_completion_prevents_late_relabeling() -> None:
    cancel_event = threading.Event()
    probe_entered = threading.Event()
    release_probe = threading.Event()
    triggers: list[int] = []

    def probe() -> bool | None:
        probe_entered.set()
        release_probe.wait(timeout=2.0)
        return True

    watcher = MicWatcher(
        probe,
        on_trigger=lambda: triggers.append(1),
        cancel_event=cancel_event,
        poll_interval=0.005,
    )
    watcher.start()
    try:
        assert probe_entered.wait(timeout=2.0)
        assert watcher.mark_completed() is True
        release_probe.set()
        watcher.stop()
        assert watcher.triggered is False
        assert cancel_event.is_set() is False
        assert triggers == []
    finally:
        release_probe.set()
        watcher.stop()

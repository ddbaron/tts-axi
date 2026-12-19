"""Offline tests for CoreAudio HAL mic probing, quiet-gap policy, and watcher races."""

from __future__ import annotations

import ctypes
import threading
from typing import Any

from tts_axi.mic import (
    _K_AUDIO_HARDWARE_BAD_OBJECT_ERROR,
    _K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST,
    _K_AUDIO_HARDWARE_UNKNOWN_PROPERTY_ERROR,
    _K_AUDIO_OBJECT_SYSTEM_OBJECT,
    _K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT,
    CoreAudioMicProbe,
    MicWatcher,
    wait_for_quiet_gap,
)


class FakeCoreAudioHAL:
    """In-memory fake CoreAudio HAL library for deterministic offline tests."""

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
        # Map object_id -> (status, value)
        self.piri_results = {} if piri_results is None else dict(piri_results)

    @staticmethod
    def _deref_selector(addr_ptr: Any) -> int:
        return int(addr_ptr._obj.mSelector)

    def AudioObjectHasProperty(self, obj_id: int, addr_ptr: Any) -> int:
        selector = self._deref_selector(addr_ptr)
        if obj_id == _K_AUDIO_OBJECT_SYSTEM_OBJECT:
            if selector == _K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST:
                return 1 if self.has_prs else 0
            return 0
        if selector == _K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT:
            if obj_id in self.piri_supported:
                return 1 if self.piri_supported[obj_id] else 0
            status, _ = self.piri_results.get(obj_id, (0, 0))
            return 1 if status == 0 else 0
        return 0

    def AudioObjectGetPropertyDataSize(
        self,
        obj_id: int,
        addr_ptr: Any,
        _qual_size: int,
        _qual: Any,
        out_size_ptr: Any,
    ) -> int:
        selector = self._deref_selector(addr_ptr)
        if (
            obj_id == _K_AUDIO_OBJECT_SYSTEM_OBJECT
            and selector == _K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST
        ):
            if self.prs_size_status != 0:
                return self.prs_size_status
            out_size_ptr._obj.value = len(self.process_ids) * ctypes.sizeof(ctypes.c_uint32)
            return 0
        return _K_AUDIO_HARDWARE_UNKNOWN_PROPERTY_ERROR

    def AudioObjectGetPropertyData(
        self,
        obj_id: int,
        addr_ptr: Any,
        _qual_size: int,
        _qual: Any,
        io_size_ptr: Any,
        out_data: Any,
    ) -> int:
        selector = self._deref_selector(addr_ptr)
        if (
            obj_id == _K_AUDIO_OBJECT_SYSTEM_OBJECT
            and selector == _K_AUDIO_HARDWARE_PROPERTY_PROCESS_OBJECT_LIST
        ):
            if self.prs_data_status != 0:
                return self.prs_data_status
            for idx, pid_obj in enumerate(self.process_ids):
                out_data[idx] = pid_obj
            io_size_ptr._obj.value = len(self.process_ids) * ctypes.sizeof(ctypes.c_uint32)
            return 0
        if selector == _K_AUDIO_PROCESS_PROPERTY_IS_RUNNING_INPUT:
            status, value = self.piri_results.get(obj_id, (0, 0))
            if status == 0:
                out_data._obj.value = value
            return status
        return _K_AUDIO_HARDWARE_UNKNOWN_PROPERTY_ERROR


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
            101: (_K_AUDIO_HARDWARE_BAD_OBJECT_ERROR, 0),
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
            101: (_K_AUDIO_HARDWARE_UNKNOWN_PROPERTY_ERROR, 0),
            102: (_K_AUDIO_HARDWARE_UNKNOWN_PROPERTY_ERROR, 0),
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


def test_wait_clear_or_unknown_initial_adds_zero_delay() -> None:
    slept: list[float] = []
    waited_clear = wait_for_quiet_gap(
        lambda: False,
        quiet_gap=1.5,
        sleep=slept.append,
    )
    assert waited_clear == 0
    assert slept == []

    waited_unknown = wait_for_quiet_gap(
        lambda: None,
        quiet_gap=1.5,
        sleep=slept.append,
    )
    assert waited_unknown == 0
    assert slept == []


def test_wait_holds_until_quiet_gap_and_resets_on_reopen() -> None:
    now = 10.0

    def clock() -> float:
        return now

    def sleep(dt: float) -> None:
        nonlocal now
        now += dt

    # 0.5s polls:
    # initial: True (t=10.0)
    # t=10.5: False (idle_since=10.5)
    # t=11.0: False (0.5s idle < 1.5s)
    # t=11.5: True  (re-opened -> reset!)
    # t=12.0: False (idle_since=12.0)
    # t=12.5: False (0.5s)
    # t=13.0: False (1.0s)
    # t=13.5: False (1.5s -> release!)
    samples = iter([True, False, False, True, False, False, False, False])
    waited = wait_for_quiet_gap(
        lambda: next(samples),
        quiet_gap=1.5,
        poll_interval=0.5,
        clock=clock,
        sleep=sleep,
    )
    assert waited == 3500
    assert now == 13.5


def test_wait_zero_quiet_gap_releases_on_first_idle_sample() -> None:
    now = 0.0

    def clock() -> float:
        return now

    def sleep(dt: float) -> None:
        nonlocal now
        now += dt

    samples = iter([True, True, False])
    waited = wait_for_quiet_gap(
        lambda: next(samples),
        quiet_gap=0.0,
        poll_interval=0.1,
        clock=clock,
        sleep=sleep,
    )
    assert waited == 200


def test_wait_unknown_during_gap_does_not_count_as_elapsed() -> None:
    now = 0.0

    def clock() -> float:
        return now

    def sleep(dt: float) -> None:
        nonlocal now
        now += dt

    # initial: True (t=0.0)
    # t=0.5: False (idle_since=0.5)
    # t=1.0: False (0.5s)
    # t=1.5: None  (unknown -> must NOT count as gap elapsed, resets idle_since)
    # t=2.0: False (idle_since=2.0)
    # t=2.5: False (0.5s)
    # t=3.0: False (1.0s)
    # t=3.5: False (1.5s -> release!)
    samples = iter([True, False, False, None, False, False, False, False])
    waited = wait_for_quiet_gap(
        lambda: next(samples),
        quiet_gap=1.5,
        poll_interval=0.5,
        clock=clock,
        sleep=sleep,
    )
    assert waited == 3500


def test_wait_sustained_unknowns_fail_open() -> None:
    now = 0.0

    def clock() -> float:
        return now

    def sleep(dt: float) -> None:
        nonlocal now
        now += dt

    samples = iter([True, None, None, None])
    waited = wait_for_quiet_gap(
        lambda: next(samples),
        quiet_gap=1.5,
        poll_interval=0.05,
        clock=clock,
        sleep=sleep,
        max_consecutive_unknowns=3,
    )
    assert waited == 150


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

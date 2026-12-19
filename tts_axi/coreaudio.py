"""Native macOS CoreAudio (AudioToolbox AudioQueue) streaming PCM playback sink."""

from __future__ import annotations

import ctypes
import functools
import threading
from collections import deque

from .contracts import failure

COREAUDIO_FRAMEWORK = "/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox"
_COREAUDIO_BUFFER_COUNT = 6
_COREAUDIO_BUFFER_BYTES = 16384
_K_AUDIO_FORMAT_LINEAR_PCM = int.from_bytes(b"lpcm", "big")
_K_LINEAR_PCM_SIGNED_PACKED = (1 << 2) | (1 << 3)


@functools.lru_cache(maxsize=1)
def _can_load_coreaudio() -> bool:
    try:
        ctypes.CDLL(COREAUDIO_FRAMEWORK)
        return True
    except OSError:
        return False


def coreaudio_available(platform: str) -> bool:
    return platform == "darwin" and _can_load_coreaudio()


class _AudioStreamBasicDescription(ctypes.Structure):
    _fields_ = [
        ("mSampleRate", ctypes.c_double),
        ("mFormatID", ctypes.c_uint32),
        ("mFormatFlags", ctypes.c_uint32),
        ("mBytesPerPacket", ctypes.c_uint32),
        ("mFramesPerPacket", ctypes.c_uint32),
        ("mBytesPerFrame", ctypes.c_uint32),
        ("mChannelsPerFrame", ctypes.c_uint32),
        ("mBitsPerChannel", ctypes.c_uint32),
        ("mReserved", ctypes.c_uint32),
    ]


class _AudioQueueBuffer(ctypes.Structure):
    _fields_ = [
        ("mAudioDataBytesCapacity", ctypes.c_uint32),
        ("mAudioData", ctypes.c_void_p),
        ("mAudioDataByteSize", ctypes.c_uint32),
        ("mUserData", ctypes.c_void_p),
        ("mPacketDescriptionCapacity", ctypes.c_uint32),
        ("mPacketDescriptions", ctypes.c_void_p),
        ("mPacketDescriptionCount", ctypes.c_uint32),
    ]


_AQ_CALLBACK = ctypes.CFUNCTYPE(
    None,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.POINTER(_AudioQueueBuffer),
)


class CoreAudioSink:
    """Native macOS streaming PCM player backed by AudioToolbox AudioQueue."""

    name = "coreaudio"
    buffers_until_finish = False
    _cancelled = False
    _active_ops = 0
    _stop_called = False
    _disposed = False

    def __init__(self, sample_rate: int) -> None:
        self._sample_rate = sample_rate
        self._carry = b""
        self._free_bufs: deque[ctypes.POINTER(_AudioQueueBuffer)] = deque()
        self._cond = threading.Condition()
        self._lifecycle = threading.Lock()
        self._in_flight = 0
        self._started = False
        self._closed = False
        self._cancelled = False
        self._active_ops = 0
        self._stop_called = False
        self._disposed = False
        self._aq = ctypes.c_void_p()

        try:
            self._at = ctypes.CDLL(COREAUDIO_FRAMEWORK)
        except OSError as exc:
            raise failure(
                f"Could not load macOS CoreAudio framework: {exc}.",
                "Install ffplay (ffmpeg) or use --output FILE to save audio instead.",
            ) from None

        self._bind_symbols()
        self._callback = _AQ_CALLBACK(self._on_buffer_done)

        asbd = _AudioStreamBasicDescription(
            mSampleRate=float(sample_rate),
            mFormatID=_K_AUDIO_FORMAT_LINEAR_PCM,
            mFormatFlags=_K_LINEAR_PCM_SIGNED_PACKED,
            mBytesPerPacket=2,
            mFramesPerPacket=1,
            mBytesPerFrame=2,
            mChannelsPerFrame=1,
            mBitsPerChannel=16,
            mReserved=0,
        )
        status = self._at.AudioQueueNewOutput(
            ctypes.byref(asbd),
            self._callback,
            None,
            None,
            None,
            0,
            ctypes.byref(self._aq),
        )
        if status != 0:
            raise failure(
                f"No audio output device available (CoreAudio status {status}).",
                "Check macOS sound output settings or use --output FILE to save audio instead.",
            )

        for _ in range(_COREAUDIO_BUFFER_COUNT):
            buf = ctypes.POINTER(_AudioQueueBuffer)()
            alloc_status = self._at.AudioQueueAllocateBuffer(
                self._aq,
                _COREAUDIO_BUFFER_BYTES,
                ctypes.byref(buf),
            )
            if alloc_status != 0:
                self.abort()
                raise failure(
                    f"CoreAudio failed to allocate audio buffer (status {alloc_status}).",
                    "Try --player ffplay or use --output FILE.",
                )
            self._free_bufs.append(buf)

    def _bind_symbols(self) -> None:
        at = self._at
        at.AudioQueueNewOutput.argtypes = [
            ctypes.POINTER(_AudioStreamBasicDescription),
            _AQ_CALLBACK,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        at.AudioQueueNewOutput.restype = ctypes.c_int32
        at.AudioQueueAllocateBuffer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.POINTER(_AudioQueueBuffer)),
        ]
        at.AudioQueueAllocateBuffer.restype = ctypes.c_int32
        at.AudioQueueEnqueueBuffer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_AudioQueueBuffer),
            ctypes.c_uint32,
            ctypes.c_void_p,
        ]
        at.AudioQueueEnqueueBuffer.restype = ctypes.c_int32
        at.AudioQueueStart.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        at.AudioQueueStart.restype = ctypes.c_int32
        at.AudioQueueFlush.argtypes = [ctypes.c_void_p]
        at.AudioQueueFlush.restype = ctypes.c_int32
        at.AudioQueueStop.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
        at.AudioQueueStop.restype = ctypes.c_int32
        at.AudioQueueDispose.argtypes = [ctypes.c_void_p, ctypes.c_uint8]
        at.AudioQueueDispose.restype = ctypes.c_int32

    def _notify_all(self) -> None:
        notify = getattr(self._cond, "notify_all", None)
        if notify is not None:
            notify()

    def _on_buffer_done(
        self,
        _user_data: ctypes.c_void_p,
        _aq: ctypes.c_void_p,
        buf_ptr: ctypes.POINTER(_AudioQueueBuffer),
    ) -> None:
        with self._cond:
            self._free_bufs.append(buf_ptr)
            self._in_flight = max(0, self._in_flight - 1)
            self._notify_all()

    def _enqueue_slice(self, data: bytes) -> None:
        with self._cond:
            if self._cancelled or self._closed:
                return
            ready = self._cond.wait_for(
                lambda: bool(self._free_bufs) or self._cancelled or self._closed,
                timeout=30.0,
            )
            if self._cancelled or self._closed:
                return
            if not ready or not self._free_bufs:
                stalled = True
                buf = None
            else:
                stalled = False
                buf = self._free_bufs.popleft()
                self._active_ops += 1

        if stalled:
            self.abort()
            raise failure(
                "CoreAudio playback stalled waiting for an audio buffer.",
                "Check macOS sound output settings or try --player ffplay.",
            )

        assert buf is not None
        failure_args: tuple[str, str] | None = None
        with self._lifecycle:
            try:
                with self._cond:
                    if self._cancelled or self._closed or self._disposed:
                        self._free_bufs.append(buf)
                        return
                ctypes.memmove(buf.contents.mAudioData, data, len(data))
                buf.contents.mAudioDataByteSize = len(data)
                with self._cond:
                    if self._cancelled or self._closed or self._disposed:
                        self._free_bufs.append(buf)
                        return
                    self._in_flight += 1

                status = self._at.AudioQueueEnqueueBuffer(self._aq, buf, 0, None)
                if status != 0:
                    with self._cond:
                        self._in_flight = max(0, self._in_flight - 1)
                        self._free_bufs.append(buf)
                        was_cancelled = self._cancelled
                    if was_cancelled:
                        return
                    failure_args = (
                        f"CoreAudio failed to enqueue audio (status {status}).",
                        "Check macOS sound output settings or try --player ffplay.",
                    )
                else:
                    need_start = False
                    with self._cond:
                        if (
                            not self._started
                            and not self._cancelled
                            and not self._closed
                            and not self._disposed
                        ):
                            self._started = True
                            need_start = True
                    if need_start:
                        start_status = self._at.AudioQueueStart(self._aq, None)
                        if start_status != 0:
                            with self._cond:
                                was_cancelled = self._cancelled
                            if was_cancelled:
                                return
                            failure_args = (
                                f"No audio output device available "
                                f"(CoreAudio start status {start_status}).",
                                "Check macOS sound output settings or use --output FILE "
                                "to save audio instead.",
                            )
            finally:
                with self._cond:
                    self._active_ops = max(0, self._active_ops - 1)
                    self._notify_all()
        if failure_args is not None:
            self.abort()
            raise failure(*failure_args)

    def write(self, chunk: bytes) -> None:
        if not chunk:
            return
        with self._cond:
            if self._cancelled or self._closed:
                return
        data = self._carry + chunk
        if len(data) % 2 == 1:
            self._carry = data[-1:]
            data = data[:-1]
        else:
            self._carry = b""
        if not data:
            return
        offset = 0
        while offset < len(data):
            with self._cond:
                if self._cancelled or self._closed:
                    return
            piece = data[offset : offset + _COREAUDIO_BUFFER_BYTES]
            self._enqueue_slice(piece)
            offset += len(piece)

    def _stop_queue_if_needed(self) -> None:
        with self._lifecycle:
            with self._cond:
                if not self._started or self._stop_called or self._disposed or not self._aq.value:
                    return
                self._stop_called = True
            # Synchronous AudioQueueStop may invoke pending buffer callbacks that acquire
            # self._cond, so never hold self._cond across this call.
            self._at.AudioQueueStop(self._aq, 1)

    def _dispose_once(self) -> None:
        with self._lifecycle:
            with self._cond:
                self._closed = True
                self._notify_all()
                if self._disposed:
                    return
                self._disposed = True
                aq_value = self._aq.value
            if aq_value:
                self._at.AudioQueueDispose(self._aq, 1)

    def finish(self) -> None:
        with self._cond:
            if self._cancelled:
                was_cancelled = True
                started = False
            elif self._closed:
                return
            else:
                was_cancelled = False
                started = self._started

        try:
            if was_cancelled:
                return
            if started:
                should_flush = False
                with self._lifecycle:
                    with self._cond:
                        if (
                            not self._cancelled
                            and not self._closed
                            and not self._disposed
                            and self._aq.value
                        ):
                            should_flush = True
                    if should_flush:
                        self._at.AudioQueueFlush(self._aq)
                if not should_flush:
                    return
                with self._cond:
                    drained = self._cond.wait_for(
                        lambda: self._in_flight == 0 or self._cancelled,
                        timeout=60.0,
                    )
                    was_cancelled = self._cancelled
                if was_cancelled:
                    return
                if not drained:
                    self._stop_queue_if_needed()
                    raise failure(
                        "CoreAudio playback stalled waiting for audio to finish.",
                        "Check macOS sound output settings or try --player ffplay.",
                    )
                self._stop_queue_if_needed()
        finally:
            self._stop_queue_if_needed()
            self._dispose_once()

    def abort(self) -> None:
        with self._cond:
            self._cancelled = True
            self._closed = True
            self._notify_all()
        try:
            self._stop_queue_if_needed()
        finally:
            self._dispose_once()

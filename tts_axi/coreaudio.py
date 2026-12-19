"""Native macOS CoreAudio (AudioToolbox AudioQueue) streaming PCM playback sink."""

from __future__ import annotations

import ctypes
import functools
import queue
import threading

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

    def __init__(self, sample_rate: int) -> None:
        self._sample_rate = sample_rate
        self._carry = b""
        self._free_bufs: queue.Queue[ctypes.POINTER(_AudioQueueBuffer)] = queue.Queue()
        self._cond = threading.Condition()
        self._in_flight = 0
        self._started = False
        self._closed = False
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
            self._free_bufs.put(buf)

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

    def _on_buffer_done(
        self,
        _user_data: ctypes.c_void_p,
        _aq: ctypes.c_void_p,
        buf_ptr: ctypes.POINTER(_AudioQueueBuffer),
    ) -> None:
        self._free_bufs.put(buf_ptr)
        with self._cond:
            self._in_flight = max(0, self._in_flight - 1)
            self._cond.notify_all()

    def _enqueue_slice(self, data: bytes) -> None:
        try:
            buf = self._free_bufs.get(timeout=30.0)
        except queue.Empty:
            self.abort()
            raise failure(
                "CoreAudio playback stalled waiting for an audio buffer.",
                "Check macOS sound output settings or try --player ffplay.",
            ) from None
        ctypes.memmove(buf.contents.mAudioData, data, len(data))
        buf.contents.mAudioDataByteSize = len(data)
        with self._cond:
            self._in_flight += 1
        status = self._at.AudioQueueEnqueueBuffer(self._aq, buf, 0, None)
        if status != 0:
            with self._cond:
                self._in_flight = max(0, self._in_flight - 1)
            self.abort()
            raise failure(
                f"CoreAudio failed to enqueue audio (status {status}).",
                "Check macOS sound output settings or try --player ffplay.",
            )
        if not self._started:
            start_status = self._at.AudioQueueStart(self._aq, None)
            if start_status != 0:
                self.abort()
                raise failure(
                    f"No audio output device available (CoreAudio start status {start_status}).",
                    "Check macOS sound output settings or use --output FILE to save audio instead.",
                )
            self._started = True

    def write(self, chunk: bytes) -> None:
        if not chunk or self._closed:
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
            piece = data[offset : offset + _COREAUDIO_BUFFER_BYTES]
            self._enqueue_slice(piece)
            offset += len(piece)

    def finish(self) -> None:
        if self._closed:
            return
        try:
            if self._started:
                self._at.AudioQueueFlush(self._aq)
                with self._cond:
                    drained = self._cond.wait_for(lambda: self._in_flight == 0, timeout=60.0)
                if not drained:
                    self._at.AudioQueueStop(self._aq, 1)
                    raise failure(
                        "CoreAudio playback stalled waiting for audio to finish.",
                        "Check macOS sound output settings or try --player ffplay.",
                    )
                self._at.AudioQueueStop(self._aq, 1)
        finally:
            self._dispose()

    def abort(self) -> None:
        if self._closed:
            return
        try:
            if self._started:
                self._at.AudioQueueStop(self._aq, 1)
        finally:
            self._dispose()

    def _dispose(self) -> None:
        if not self._closed:
            self._closed = True
            if self._aq.value:
                self._at.AudioQueueDispose(self._aq, 1)

"""Audio in and out: a gap-free clip player, a push-to-talk recorder, and a continuous mic stream."""

from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from collections import deque
from collections.abc import Callable

import numpy as np

log = logging.getLogger("fikiti")

# A working stream calls back every few milliseconds, even when silent. This long
# without a callback means its device has gone (Bluetooth headphones disconnected, mic unplugged).
STALL_SECONDS = 2.0
RETRY_SECONDS = 3.0


def _notify(message: str) -> None:
    print(f"\n({message})", file=sys.stderr, flush=True)


class Devices:
    """The long-lived streams, so they can all be reopened after a device goes away.

    PortAudio only sees the devices that existed when it started, so recovering
    means closing every stream, re-initializing PortAudio so it rescans, and
    reopening each stream on whatever the defaults are now.
    """

    def __init__(self, notify: Callable[[str], None] = _notify, clock=time.monotonic) -> None:
        self.streams: list = []
        self.notify = notify
        self.clock = clock
        self._last_attempt = float("-inf")
        self._recovering = threading.Lock()  # the mic (worker thread) and speaker may both notice

    def register(self, stream) -> None:
        if stream not in self.streams:
            self.streams.append(stream)

    def unregister(self, stream) -> None:
        if stream in self.streams:
            self.streams.remove(stream)

    def recover(self, force: bool = False) -> bool:
        """Reconnect every stream. Rate-limited unless `force`. Returns whether all reopened."""
        if not self._recovering.acquire(blocking=False):
            return False  # another thread is already reconnecting
        try:
            if not force and self.clock() - self._last_attempt < RETRY_SECONDS:
                return False
            self._last_attempt = self.clock()
            return self._reconnect()
        finally:
            self._recovering.release()

    def _reconnect(self) -> bool:
        import sounddevice as sd

        log.warning("an audio device stopped responding; rescanning devices")
        for stream in self.streams:
            stream._close_stream(abort=True)
        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            log.exception("couldn't re-initialize PortAudio")
        ok = True
        for stream in list(self.streams):
            try:
                stream._open_stream()
            except Exception as e:
                ok = False
                log.warning("couldn't reopen %s: %s", type(stream).__name__, e)
                stream._open_failed()
        self.notify("audio devices changed; reconnected" if ok else "an audio device isn't available; will keep trying")
        return ok


devices = Devices()


class AudioPlayer:
    """Plays mono float32 clips in order, gap-free, and can stop mid-clip instantly.

    The output stream stays open and emits silence when there's nothing to play,
    so starting the next clip has no device start-up delay. If the device can't play
    at `sample_rate` (many USB and HDMI outputs only do 48 kHz), clips are resampled.
    """

    def __init__(self, sample_rate: int, device: int | str | None = None, clock=time.monotonic) -> None:
        self.sample_rate = sample_rate
        self.device = device
        self._stream_rate = sample_rate
        self.first_sound_at: float | None = None  # perf_counter() when sound first started; reset by caller
        self._clock = clock
        self._last_callback = 0.0
        self._stalls = 0
        self._clips: deque[np.ndarray] = deque()
        self._current: np.ndarray | None = None
        self._pos = 0
        self._lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._stream = None

    def start(self) -> None:
        self._open_stream()
        devices.register(self)

    def close(self) -> None:
        self.stop()
        devices.unregister(self)
        self._close_stream()

    def check(self) -> None:
        """Call while waiting for playback: reconnects if the output device stopped responding.

        If it still won't play after reconnecting, the queued audio is dropped so
        that nothing waits forever for sound that can't come out.
        """
        if not self.is_playing or self._clock() - self._last_callback <= STALL_SECONDS:
            return
        self._stalls += 1
        if self._stalls > 1 or self._stream is None:
            log.warning("audio output isn't working; dropping queued audio")
            self.stop()
        devices.recover()
        self._last_callback = self._clock()  # give the reopened stream time to start

    def _open_stream(self) -> None:
        import sounddevice as sd

        def open_at(rate: int):
            return sd.OutputStream(samplerate=rate, channels=1, dtype="float32", latency="low",
                                   device=self.device, callback=self._callback)

        try:
            stream, self._stream_rate = open_at(self.sample_rate), self.sample_rate
        except sd.PortAudioError:
            native = int(sd.query_devices(self.device, "output")["default_samplerate"])
            stream, self._stream_rate = open_at(native), native
        stream.start()
        self._stream = stream
        self._last_callback = self._clock()

    def _close_stream(self, abort: bool = False) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort() if abort else stream.stop()  # abort: don't wait on a vanished device
                stream.close()
            except Exception as e:
                log.debug("closing the output stream failed: %s", e)

    def _open_failed(self) -> None:
        self.stop()

    def __enter__(self) -> AudioPlayer:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def play(self, samples: np.ndarray) -> None:
        clip = np.ascontiguousarray(resample(samples, self.sample_rate, self._stream_rate), dtype=np.float32)
        if clip.size == 0:
            return
        with self._lock:
            self._clips.append(clip)
            self._idle.clear()

    def stop(self) -> None:
        """Drop everything queued and silence the current clip."""
        with self._lock:
            self._clips.clear()
            self._current = None
            self._pos = 0
            self._idle.set()

    @property
    def is_playing(self) -> bool:
        return not self._idle.is_set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout)

    def _callback(self, outdata, frames: int, time_info, status) -> None:
        self._last_callback = self._clock()
        self._stalls = 0
        out = outdata[:, 0]
        filled = 0
        with self._lock:
            while filled < frames:
                if self._current is None:
                    if not self._clips:
                        break
                    self._current, self._pos = self._clips.popleft(), 0
                n = min(frames - filled, len(self._current) - self._pos)
                out[filled : filled + n] = self._current[self._pos : self._pos + n]
                filled += n
                self._pos += n
                if self._pos >= len(self._current):
                    self._current = None
            out[filled:] = 0
            if filled and self.first_sound_at is None:
                self.first_sound_at = time.perf_counter()
            if self._current is None and not self._clips:
                self._idle.set()


class Recorder:
    """Records mono float32 audio from the microphone between start() and stop().

    The input stream is opened only while recording. If the device can't capture at
    `sample_rate` directly, it records at the device's own rate and resamples.
    """

    def __init__(self, sample_rate: int = 16_000, max_seconds: float = 30.0, device: int | str | None = None) -> None:
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds
        self.device = device
        self.truncated = False
        self._chunks: list[np.ndarray] = []
        self._frames = 0
        self._max_frames = 0
        self._stream_rate = sample_rate
        self._stream = None

    @property
    def recording(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        self._chunks, self._frames, self.truncated = [], 0, False
        try:
            self._stream, self._stream_rate = open_input(self._callback, self.sample_rate, self.device)
        except Exception:
            devices.recover(force=True)  # PortAudio may only know about a mic that has since gone
            self._stream, self._stream_rate = open_input(self._callback, self.sample_rate, self.device)
        self._max_frames = int(self.max_seconds * self._stream_rate)
        self._stream.start()

    def stop(self) -> np.ndarray:
        """Stop recording and return the audio at `sample_rate`."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        audio = np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)
        self._chunks = []
        return resample(audio, self._stream_rate, self.sample_rate)

    def _callback(self, indata, frames: int, time_info, status) -> None:
        room = self._max_frames - self._frames
        if room <= 0:
            self.truncated = True
            return
        chunk = indata[: min(frames, room), 0].copy()
        self._chunks.append(chunk)
        self._frames += len(chunk)


class MicStream:
    """Continuous microphone input delivered as fixed-size frames, for hands-free listening.

    Unlike Recorder, the stream stays open for the whole session. While paused
    (Fikiti is thinking or talking) audio is thrown away, and for a short delay
    after resuming too, so Fikiti doesn't hear the tail of its own voice.
    """

    def __init__(
        self,
        sample_rate: int = 16_000,
        frame_size: int = 512,
        device: int | str | None = None,
        clock=time.monotonic,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_size = frame_size
        self.device = device
        self._clock = clock
        self._queue: queue.Queue[np.ndarray] = queue.Queue()
        self._buffer = np.zeros(0, dtype=np.float32)
        self._paused = False
        self._ignore_until = 0.0
        self._stream = None
        self._stream_rate = sample_rate
        self._last_callback = 0.0

    def start(self) -> None:
        self._open_stream()
        devices.register(self)

    def close(self) -> None:
        devices.unregister(self)
        self._close_stream()

    def _open_stream(self) -> None:
        stream, self._stream_rate = open_input(self._callback, self.sample_rate, self.device, blocksize=self.frame_size)
        stream.start()
        self._stream = stream
        self._last_callback = self._clock()

    def _close_stream(self, abort: bool = False) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.abort() if abort else stream.stop()
                stream.close()
            except Exception as e:
                log.debug("closing the input stream failed: %s", e)

    def _open_failed(self) -> None:
        pass  # read() keeps retrying, rate-limited, until a microphone is back

    def __enter__(self) -> MicStream:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def pause(self) -> None:
        self._paused = True
        self._discard()

    def resume(self, delay: float = 0.0) -> None:
        """Start delivering audio again, ignoring the first `delay` seconds of it."""
        self._discard()
        self._ignore_until = self._clock() + delay
        self._paused = False

    def read(self, timeout: float | None = None) -> np.ndarray | None:
        """The next `frame_size` samples, or None if none arrived within `timeout`."""
        while len(self._buffer) < self.frame_size:
            try:
                block = self._queue.get(timeout=timeout)
            except queue.Empty:
                if self._stream is None or self._clock() - self._last_callback > STALL_SECONDS:
                    devices.recover()  # the mic has gone quiet in a way a working one never does
                return None
            self._buffer = np.concatenate([self._buffer, block])
        frame, self._buffer = self._buffer[: self.frame_size], self._buffer[self.frame_size :]
        return frame

    def _discard(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._buffer = np.zeros(0, dtype=np.float32)

    def _callback(self, indata, frames: int, time_info, status) -> None:
        self._last_callback = self._clock()
        if self._paused or self._clock() < self._ignore_until:
            return
        # Copy: PortAudio reuses `indata` for the next block.
        self._queue.put(resample(indata[:, 0].copy(), self._stream_rate, self.sample_rate))


def output_device_name(device: int | str | None = None) -> str:
    """The output device's name (e.g. "USB Audio Device"), or "" if unknown."""
    try:
        import sounddevice as sd

        return str(sd.query_devices(device, "output")["name"])
    except Exception:
        return ""


def open_input(callback, rate: int, device: int | str | None, blocksize: int = 0):
    """Open a mono float32 input stream at `rate`, or at the device's own rate if it refuses.

    Returns (stream, actual rate). The stream isn't started.
    """
    import sounddevice as sd

    def open_at(r: int):
        block = blocksize * r // rate if blocksize else 0
        return sd.InputStream(
            samplerate=r, channels=1, dtype="float32", device=device, blocksize=block, callback=callback
        )

    try:
        return open_at(rate), rate
    except sd.PortAudioError:
        native = int(sd.query_devices(device, "input")["default_samplerate"])
        return open_at(native), native


def chime(sample_rate: int, volume: float = 0.15) -> np.ndarray:
    """A soft rising two-note sound (~150 ms), played when Fikiti wakes up."""
    notes = []
    for freq in (660.0, 990.0):
        t = np.arange(int(0.07 * sample_rate)) / sample_rate
        envelope = np.minimum(1.0, np.minimum(t, t[-1] - t) / 0.01)  # 10 ms fades, no clicks
        notes.append(np.sin(2 * np.pi * freq * t) * envelope)
    return (np.concatenate(notes) * volume).astype(np.float32)


def resample(audio: np.ndarray, from_rate: int, to_rate: int) -> np.ndarray:
    """Linear-interpolation resampling: plenty for speech recognition."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if from_rate == to_rate or audio.size == 0:
        return audio
    n = round(len(audio) * to_rate / from_rate)
    positions = np.linspace(0, len(audio) - 1, n)
    return np.interp(positions, np.arange(len(audio)), audio).astype(np.float32)

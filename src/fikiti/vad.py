"""Hands-free listening: find complete utterances in a continuous microphone stream."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Protocol

import numpy as np

from .config import ListenConfig

SAMPLE_RATE = 16_000
FRAME = 512  # samples per VAD frame at 16 kHz (32 ms), fixed by the Silero model
FRAME_MS = FRAME * 1000 // SAMPLE_RATE
_CONTEXT = 64  # samples of the previous frame the model expects in front of each frame


class SileroVAD:
    """Silero voice activity detection, run directly with onnxruntime.

    Mirrors the official wrapper (silero_vad.utils_vad.OnnxWrapper) without
    needing torch at runtime: each 512-sample frame is fed with the last 64
    samples of the previous one in front, plus the model's recurrent state.
    """

    def __init__(self) -> None:
        from importlib.resources import files

        import onnxruntime as rt

        options = rt.SessionOptions()
        options.intra_op_num_threads = 1  # a tiny model: more threads only add overhead
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        path = files("silero_vad.data") / "silero_vad.onnx"
        self._session = rt.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, _CONTEXT), dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        """Probability (0–1) that this 512-sample frame contains speech."""
        x = np.concatenate([self._context, np.asarray(frame, dtype=np.float32).reshape(1, FRAME)], axis=1)
        out, self._state = self._session.run(None, {"input": x, "state": self._state, "sr": self._sr})
        self._context = x[:, -_CONTEXT:]
        return float(out[0, 0])


class UtteranceDetector:
    """Turns a stream of (frame, speech probability) pairs into whole utterances.

    Speech starts on one frame at or above `threshold` and continues while
    frames stay above a lower threshold, so brief dips mid-word don't end it.
    It ends after `end_silence_ms` below that, or at `max_seconds`.
    """

    def __init__(self, cfg: ListenConfig, max_seconds: float) -> None:
        self.cfg = cfg
        self._start = cfg.threshold
        self._continue = max(cfg.threshold - 0.15, 0.05)
        self._end_frames = max(1, cfg.end_silence_ms // FRAME_MS)
        self._min_voiced = max(1, cfg.min_speech_ms // FRAME_MS)
        self._max_frames = int(max_seconds * 1000 // FRAME_MS)
        self._pre_roll: deque[np.ndarray] = deque(maxlen=max(0, cfg.pre_roll_ms // FRAME_MS))
        self.reset()

    @property
    def in_speech(self) -> bool:
        return self._frames is not None

    @property
    def heard_speech(self) -> bool:
        """The utterance in progress already has enough speech to count (it isn't just a cough)."""
        return self._frames is not None and self._voiced >= self._min_voiced

    def reset(self) -> None:
        self._pre_roll.clear()
        self._frames: list[np.ndarray] | None = None
        self._voiced = 0
        self._silent = 0

    def feed(self, frame: np.ndarray, prob: float) -> np.ndarray | None:
        """Returns the utterance's audio when one has just ended, else None."""
        if self._frames is None:
            if prob < self._start:
                self._pre_roll.append(frame)
                return None
            self._frames = [*self._pre_roll, frame]
            self._pre_roll.clear()
            self._voiced, self._silent = 1, 0
            return None

        self._frames.append(frame)
        if prob >= self._continue:
            self._voiced += 1
            self._silent = 0
        else:
            self._silent += 1
        if self._silent < self._end_frames and len(self._frames) < self._max_frames:
            return None

        frames, voiced, silent = self._frames, self._voiced, self._silent
        self.reset()
        if voiced < self._min_voiced:
            return None  # a cough or a click, not speech
        keep = len(frames) - max(0, silent - 3)  # drop the trailing quiet, keeping ~100 ms of it
        return np.concatenate(frames[:keep])


class FrameSource(Protocol):
    def read(self, timeout: float) -> np.ndarray | None: ...


class Listener:
    """Waits for the next utterance on a microphone stream.

    `on_state` is told "hearing" when speech starts, "listening" when it ends
    or turns out to be noise, and "muted" once if the microphone delivers
    nothing but digital silence (usually a missing macOS permission).
    """

    def __init__(self, cfg: ListenConfig, max_seconds: float, stream: FrameSource, vad: Callable) -> None:
        self.stream = stream
        self.vad = vad
        self.detector = UtteranceDetector(cfg, max_seconds)
        self._frames_seen = 0
        self._heard_signal = False

    def reset(self) -> None:
        """Forget any half-heard speech, e.g. after Fikiti has been talking."""
        self.detector.reset()
        if hasattr(self.vad, "reset"):
            self.vad.reset()

    def next_utterance(self, on_state: Callable[[str], None] = lambda state: None) -> np.ndarray:
        while True:
            frame = self.stream.read(timeout=0.1)  # short timeout keeps Ctrl-C responsive
            if frame is not None and (utterance := self.step(frame, on_state)) is not None:
                return utterance

    def step(self, frame: np.ndarray, on_state: Callable[[str], None] = lambda state: None) -> np.ndarray | None:
        """Process one frame; returns an utterance when one has just ended."""
        self._watch_for_mute(frame, on_state)
        was_speaking = self.detector.in_speech
        utterance = self.detector.feed(frame, self.vad(frame))
        if self.detector.in_speech != was_speaking:
            on_state("hearing" if self.detector.in_speech else "listening")
        return utterance

    def _watch_for_mute(self, frame: np.ndarray, on_state: Callable[[str], None]) -> None:
        if self._heard_signal:
            return
        if np.any(frame):
            self._heard_signal = True
            return
        self._frames_seen += 1
        if self._frames_seen == 1000 // FRAME_MS:  # a full second of exact zeros
            on_state("muted")

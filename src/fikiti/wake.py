"""Wake word detection with openWakeWord."""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

CHUNK = 1280  # openWakeWord scores audio in 80 ms chunks of 16 kHz, 16-bit samples


class WakeError(RuntimeError):
    """The wake word model can't be loaded; the message is safe to show the user."""


class WakeWordDetector:
    """Listens for one wake phrase in 16 kHz float32 frames of any size.

    `model` is a built-in openWakeWord model name (hey_jarvis, alexa,
    hey_mycroft, hey_marvin) or a path to a custom-trained .onnx model.
    """

    def __init__(self, model: str = "hey_jarvis", threshold: float = 0.5) -> None:
        import openwakeword
        from openwakeword.model import Model

        builtin = {name: info["model_path"] for name, info in openwakeword.models.items()
                   if name not in ("timer", "weather")}  # those two detect requests, not wake phrases
        if model in builtin:
            path = builtin[model]
        elif Path(model).expanduser().exists():
            path = str(Path(model).expanduser())
        else:
            raise WakeError(f"Unknown wake word model {model!r}. Built-in: {', '.join(sorted(builtin))}, "
                            "or give the path to a custom .onnx model.")

        with warnings.catch_warnings():  # it asks for CUDA first, which a Mac doesn't have
            warnings.filterwarnings("ignore", message=".*CUDAExecutionProvider.*")
            self._model = Model(wakeword_model_paths=[path])
        self._key = next(iter(self._model.models))
        self._blank_features = self._model.preprocessor.feature_buffer.copy()
        self.threshold = threshold
        self.phrase = re.sub(r"_v\d+(\.\d+)*$", "", Path(path).stem).replace("_", " ")  # "hey jarvis"
        self.last_score = 0.0
        self._pending = np.zeros(0, dtype=np.int16)

    def __call__(self, frame: np.ndarray) -> bool:
        """Feed audio; True if the wake phrase was just heard (the detector then resets itself)."""
        pcm = (np.clip(np.asarray(frame, dtype=np.float32), -1.0, 1.0) * 32767).astype(np.int16)
        self._pending = np.concatenate([self._pending, pcm])
        while len(self._pending) >= CHUNK:
            chunk, self._pending = self._pending[:CHUNK], self._pending[CHUNK:]
            self.last_score = float(self._model.predict(chunk)[self._key])
            if self.last_score >= self.threshold:
                self.reset()
                return True
        return False

    def reset(self) -> None:
        """Forget recent audio, so the phrase that just fired can't fire again.

        openWakeWord's own reset() only clears past scores; the audio features of
        the last ~1.3 s (which still contain the phrase) stay, so clear those too.
        Relies on openWakeWord 0.4 internals, which pyproject.toml pins.
        """
        pre = self._model.preprocessor
        pre.raw_data_buffer.clear()
        pre.melspectrogram_buffer = np.ones((76, 32))
        pre.accumulated_samples = 0
        pre.feature_buffer = self._blank_features.copy()
        self._model.reset()
        self._pending = np.zeros(0, dtype=np.int16)


def strip_wake_phrase(text: str, phrase: str) -> tuple[str, bool]:
    """Remove the wake phrase, and anything said before it, from a transcript.

    Whisper writes it many ways ("Hey Jarvis,", "hey, jarvis.", "Jarvis"), so the
    last word of the phrase is enough. Returns (the rest, whether it was found).
    """
    words = [re.escape(w) for w in phrase.lower().split()]
    if not words:
        return text.strip(), False
    pattern = r"\b(?:" + r"\W+".join(words) + r"|" + words[-1] + r")\b[\W_]*"
    matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
    if not matches:
        return text.strip(), False
    rest = text[matches[-1].end() :].strip()
    return (rest[:1].upper() + rest[1:]), True

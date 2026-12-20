"""Kokoro text-to-speech."""

from __future__ import annotations

import subprocess
import sys

import numpy as np

from .config import TTSConfig


class TTSError(RuntimeError):
    """Speech synthesis can't start; the message is safe to show the user."""


class KokoroTTS:
    def __init__(self, cfg: TTSConfig) -> None:
        for path in (cfg.model_path, cfg.voices_path):
            if not path.exists():
                raise TTSError(f"Kokoro file missing: {path}. Run `uv run fikiti download-models`.")

        # Imported here so text-only runs don't pay for loading onnxruntime.
        import onnxruntime as rt
        from kokoro_onnx import SAMPLE_RATE, Kokoro

        options = rt.SessionOptions()
        if threads := _performance_cores():
            # On Apple Silicon, spreading work onto the efficiency cores makes each
            # inference slower (measured ~28% on an M1 Max), so use only the fast ones.
            options.intra_op_num_threads = threads
        # Idle onnxruntime threads busy-wait by default, stealing CPU from Ollama while
        # both run at once. Off, synthesis during generation went from ~580 to ~370 ms
        # and Ollama from ~95 to ~160 tokens/s (M1 Max).
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        session = rt.InferenceSession(str(cfg.model_path), options, providers=["CPUExecutionProvider"])

        self.cfg = cfg
        self.sample_rate = SAMPLE_RATE
        self._kokoro = Kokoro.from_session(session, str(cfg.voices_path))
        voices = self._kokoro.get_voices()
        if cfg.voice not in voices:
            raise TTSError(f"Unknown Kokoro voice {cfg.voice!r}. Available: {', '.join(voices)}")

    def synthesize(self, text: str) -> np.ndarray:
        samples, _ = self._kokoro.create(text, voice=self.cfg.voice, speed=self.cfg.speed, lang=self.cfg.lang)
        return np.asarray(samples, dtype=np.float32).reshape(-1)


def _performance_cores() -> int | None:
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True, check=True
        ).stdout
        return int(out)
    except (OSError, ValueError, subprocess.CalledProcessError):
        return None  # Intel Mac or older macOS: let onnxruntime decide

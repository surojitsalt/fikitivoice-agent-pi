"""Text to speech with a Piper voice, run by sherpa-onnx."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import TTSConfig


class TTSError(RuntimeError):
    """Speech synthesis can't start; the message is safe to show the user."""


def voice_file(model_dir: Path) -> Path | None:
    """The voice's .onnx file: each Piper voice folder holds exactly one, named after the voice."""
    return next(iter(sorted(model_dir.glob("*.onnx"))), None)


class PiperTTS:
    def __init__(self, cfg: TTSConfig) -> None:
        model = voice_file(cfg.model_dir)
        if model is None or not (cfg.model_dir / "tokens.txt").exists() or not (cfg.model_dir / "espeak-ng-data").is_dir():
            raise TTSError(f"Voice files missing from {cfg.model_dir}. Run `uv run fikiti download-models`.")

        import sherpa_onnx  # imported here so text-only runs don't load it

        config = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(model),
                    tokens=str(cfg.model_dir / "tokens.txt"),
                    data_dir=str(cfg.model_dir / "espeak-ng-data"),
                ),
                num_threads=cfg.threads,
            ),
        )
        if not config.validate():
            raise TTSError(f"The voice in {cfg.model_dir} can't be used (sherpa-onnx rejected it).")
        self.cfg = cfg
        self._tts = sherpa_onnx.OfflineTts(config)
        self.sample_rate = self._tts.sample_rate

    def synthesize(self, text: str) -> np.ndarray:
        audio = self._tts.generate(text, sid=self.cfg.speaker, speed=self.cfg.speed)
        return np.asarray(audio.samples, dtype=np.float32).reshape(-1)

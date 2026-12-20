"""Speech to text with Moonshine, a small model made for devices like the Raspberry Pi."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .config import STTConfig

SAMPLE_RATE = 16_000  # what Moonshine expects
MIN_SECONDS = 0.3
MODEL_FILES = ("encoder_model.ort", "decoder_model_merged.ort", "tokens.txt")

# What Moonshine writes for plain background noise (measured on white noise). Nobody
# says only this to an assistant, so it's treated as hearing nothing.
NOISE_TEXTS = {"you", "you you"}

SILENT_MIC_HELP = (
    "The microphone is recording complete silence. Check that it's plugged in and chosen as the "
    "input device, and that it isn't muted or turned down (run `alsamixer`, then press F4)."
)


class STTError(RuntimeError):
    """Speech recognition can't start; the message is safe to show the user."""


@dataclass
class Transcript:
    text: str
    problem: str | None = None  # why nothing was recognized, in words for the user


class MoonshineSTT:
    sample_rate = SAMPLE_RATE

    def __init__(self, cfg: STTConfig) -> None:
        missing = [name for name in MODEL_FILES if not (cfg.model_dir / name).exists()]
        if missing:
            raise STTError(f"Speech recognition files missing from {cfg.model_dir}: {', '.join(missing)}. "
                           "Run `uv run fikiti download-models`.")

        import sherpa_onnx  # imported here so text-only runs don't load it

        self.cfg = cfg
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
            encoder=str(cfg.model_dir / "encoder_model.ort"),
            decoder=str(cfg.model_dir / "decoder_model_merged.ort"),
            tokens=str(cfg.model_dir / "tokens.txt"),
            num_threads=cfg.threads,
        )

    def warm_up(self) -> None:
        """Run the model once, so the first real question isn't slower than the rest."""
        self._run(np.zeros(SAMPLE_RATE, dtype=np.float32))

    def transcribe(self, audio: np.ndarray) -> Transcript:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(audio) < MIN_SECONDS * SAMPLE_RATE:
            return Transcript("", "That was too short. Speak after pressing Enter, then press Enter again.")
        if not np.any(audio):
            return Transcript("", SILENT_MIC_HELP)
        text = self._run(audio).strip()
        if is_noise(text):
            text = ""
        return Transcript(text, None if text else "I didn't catch that.")

    def _run(self, audio: np.ndarray) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio)
        self._recognizer.decode_stream(stream)
        return stream.result.text


def is_noise(text: str) -> bool:
    return re.sub(r"[^a-z ]", "", text.lower()).strip() in NOISE_TEXTS | {""} and not re.search(r"\d", text)

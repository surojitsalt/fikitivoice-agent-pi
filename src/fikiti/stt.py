"""Speech to text with Whisper on the Apple Silicon GPU (mlx-whisper)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import STTConfig

SAMPLE_RATE = 16_000  # what Whisper expects
MIN_SECONDS = 0.3

# Whisper invents text ("Thank you.") for background noise. Those segments come
# back with a high no-speech probability but a log-probability just above
# Whisper's own -1.0 cutoff (measured about -0.96), so we use a stricter one.
# Real speech measured: no_speech ≈ 0.01, avg_logprob ≈ -0.2.
NO_SPEECH_PROB = 0.6
NOISE_LOGPROB = -0.5


MIC_PERMISSION_HELP = (
    "The microphone is recording complete silence. Check that your terminal app is allowed "
    "to use it: System Settings → Privacy & Security → Microphone."
)


class STTError(RuntimeError):
    """Speech recognition can't start; the message is safe to show the user."""


@dataclass
class Transcript:
    text: str
    problem: str | None = None  # why nothing was recognized, in words for the user


class WhisperSTT:
    sample_rate = SAMPLE_RATE

    def __init__(self, cfg: STTConfig) -> None:
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()  # mlx-whisper's cache lookup would otherwise draw a progress bar
        try:
            snapshot_download(cfg.model, local_files_only=True)
        except Exception as e:
            raise STTError(
                f"Whisper model {cfg.model} isn't downloaded. Run `uv run fikiti download-models`."
            ) from e

        import mlx_whisper  # imported here so text-only runs don't load MLX

        self.cfg = cfg
        self._transcribe = mlx_whisper.transcribe

    def warm_up(self) -> None:
        """Load the model and compile GPU kernels (~0.8 s) before the user is waiting."""
        self._run(np.zeros(SAMPLE_RATE, dtype=np.float32))

    def transcribe(self, audio: np.ndarray) -> Transcript:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if len(audio) < MIN_SECONDS * SAMPLE_RATE:
            return Transcript("", "That was too short. Speak after pressing Enter, then press Enter again.")
        if not np.any(audio):
            return Transcript("", MIC_PERMISSION_HELP)
        text = " ".join(seg["text"].strip() for seg in self._run(audio) if is_speech(seg)).strip()
        return Transcript(text, None if text else "I didn't catch that.")

    def _run(self, audio: np.ndarray) -> list[dict]:
        result = self._transcribe(
            audio,
            path_or_hf_repo=self.cfg.model,
            language=self.cfg.language,
            initial_prompt=self.cfg.initial_prompt,
            condition_on_previous_text=False,  # each utterance stands alone
        )
        return result["segments"]


def is_speech(segment: dict) -> bool:
    return not (segment["no_speech_prob"] > NO_SPEECH_PROB and segment["avg_logprob"] < NOISE_LOGPROB)

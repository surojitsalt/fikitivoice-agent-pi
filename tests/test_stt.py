import numpy as np
import pytest

from fikiti.config import STTConfig
from fikiti.stt import SAMPLE_RATE, WhisperSTT, is_speech

SPEECH = {"text": " What is the capital of France?", "no_speech_prob": 0.01, "avg_logprob": -0.18}
NOISE = {"text": " Thank you.", "no_speech_prob": 0.9, "avg_logprob": -0.96}  # measured on white noise


def make_stt(segments, **cfg):
    """A WhisperSTT whose Whisper call is faked, so no model is loaded."""
    stt = WhisperSTT.__new__(WhisperSTT)
    stt.cfg = STTConfig(**cfg)
    stt.calls = []

    def fake_transcribe(audio, **kwargs):
        stt.calls.append(kwargs)
        return {"segments": segments}

    stt._transcribe = fake_transcribe
    return stt


def voice(seconds=1.0):
    return np.full(int(seconds * SAMPLE_RATE), 0.05, dtype=np.float32)


@pytest.mark.parametrize(
    "segment, expected",
    [
        (SPEECH, True),
        (NOISE, False),
        ({"no_speech_prob": 0.7, "avg_logprob": -0.3}, True),  # confident despite the no-speech score
        ({"no_speech_prob": 0.3, "avg_logprob": -1.2}, True),  # unsure, but probably speech
    ],
)
def test_is_speech(segment, expected):
    assert is_speech(segment) is expected


def test_transcribes_speech_with_configured_options():
    stt = make_stt([SPEECH], language="en", initial_prompt="Talking to Fikiti.")
    result = stt.transcribe(voice())
    assert result.text == "What is the capital of France?"
    assert result.problem is None
    call = stt.calls[0]
    assert call["language"] == "en"
    assert call["initial_prompt"] == "Talking to Fikiti."
    assert call["condition_on_previous_text"] is False


def test_noise_hallucinations_are_dropped():
    stt = make_stt([NOISE])
    result = stt.transcribe(voice())
    assert result.text == ""
    assert result.problem == "I didn't catch that."


def test_only_speech_segments_are_kept():
    later = {**SPEECH, "text": " And its population?"}
    assert make_stt([SPEECH, NOISE, later]).transcribe(voice()).text == (
        "What is the capital of France? And its population?"
    )


def test_too_short_recording_skips_whisper():
    stt = make_stt([SPEECH])
    result = stt.transcribe(voice(0.1))
    assert result.text == "" and "too short" in result.problem
    assert stt.calls == []


def test_digital_silence_points_at_microphone_permission():
    stt = make_stt([SPEECH])
    result = stt.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert result.text == "" and "Privacy & Security" in result.problem
    assert stt.calls == []

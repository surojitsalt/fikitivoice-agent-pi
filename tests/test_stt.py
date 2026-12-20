from types import SimpleNamespace

import numpy as np
import pytest

from fikiti.config import STTConfig
from fikiti.stt import SAMPLE_RATE, MoonshineSTT, STTError, is_noise


def make_stt(text):
    """A MoonshineSTT whose recognizer is faked, so no model is loaded."""
    stt = MoonshineSTT.__new__(MoonshineSTT)
    stt.cfg = STTConfig()
    stt.runs = 0

    class Recognizer:
        def create_stream(self):
            return SimpleNamespace(accept_waveform=lambda rate, audio: None, result=SimpleNamespace(text=""))

        def decode_stream(self, stream):
            stt.runs += 1
            stream.result.text = text

    stt._recognizer = Recognizer()
    return stt


def voice(seconds=1.0):
    return np.full(int(seconds * SAMPLE_RATE), 0.05, dtype=np.float32)


def test_transcribes_speech():
    result = make_stt(" What is the capital of France? ").transcribe(voice())
    assert result.text == "What is the capital of France?" and result.problem is None


@pytest.mark.parametrize(
    "text, noise",
    [("You", True), ("you.", True), ("", True), ("...", True), ("Thank you.", False), ("5", False), ("Are you there?", False)],
)
def test_is_noise(text, noise):
    assert is_noise(text) is noise


def test_noise_is_not_taken_for_speech():
    result = make_stt("You").transcribe(voice())
    assert result.text == "" and result.problem == "I didn't catch that."


def test_too_short_recording_skips_the_model():
    stt = make_stt("Hi")
    result = stt.transcribe(voice(0.1))
    assert result.text == "" and "too short" in result.problem
    assert stt.runs == 0


def test_digital_silence_points_at_the_microphone():
    stt = make_stt("Hi")
    result = stt.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))
    assert result.text == "" and "plugged in" in result.problem
    assert stt.runs == 0


def test_missing_model_says_how_to_get_it(tmp_path):
    with pytest.raises(STTError, match="download-models"):
        MoonshineSTT(STTConfig(model_dir=tmp_path))

"""The real speech models, end to end. Skipped until `fikiti download-models` has been run."""

from pathlib import Path

import numpy as np
import pytest

from fikiti.audio import resample
from fikiti.config import STTConfig, TTSConfig
from fikiti.stt import MODEL_FILES, MoonshineSTT
from fikiti.tts import PiperTTS, voice_file

MODELS = Path(__file__).parent.parent / "models"
STT_DIR, TTS_DIR = MODELS / "moonshine-tiny-en", MODELS / "piper-amy"


def test_the_speech_library_loads():
    import sherpa_onnx  # its engine is in a separate package, which is easy to lose

    assert sherpa_onnx.OfflineTts and sherpa_onnx.OfflineRecognizer


needs_models = pytest.mark.skipif(
    not (STT_DIR / MODEL_FILES[0]).exists() or voice_file(TTS_DIR) is None, reason="models not downloaded"
)


@pytest.fixture(scope="module")
def voice():
    return PiperTTS(TTSConfig(model_dir=TTS_DIR))


@pytest.fixture(scope="module")
def ears():
    return MoonshineSTT(STTConfig(model_dir=STT_DIR))


@needs_models
@pytest.mark.parametrize("text", ["Set a timer for five minutes.", "What is the capital of France?"])
def test_it_understands_its_own_voice(voice, ears, text):
    heard = ears.transcribe(resample(voice.synthesize(text), voice.sample_rate, ears.sample_rate)).text
    assert heard.lower().replace("5", "five").strip(".?") == text.lower().strip(".?")


@needs_models
def test_background_noise_is_not_words(ears):
    noise = np.random.default_rng(0).normal(0, 0.05, 3 * ears.sample_rate).astype(np.float32)
    assert ears.transcribe(noise).text == ""


@needs_models
def test_the_wake_word_is_heard_once_and_only_when_said(voice):
    from fikiti.wake import WakeWordDetector

    detector, quiet = WakeWordDetector(), np.zeros(16_000, dtype=np.float32)

    def wakes(text):
        speech = resample(voice.synthesize(text), voice.sample_rate, 16_000)
        audio = np.concatenate([quiet, speech, quiet])
        return sum(detector(audio[i:i + 512]) for i in range(0, len(audio), 512))

    assert wakes("Hey fikiti, what time is it?") == 1
    assert wakes("Good morning. What is the weather like, and is the kitchen free?") == 0

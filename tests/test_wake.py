import numpy as np
import pytest

from fikiti.wake import CHUNK, WakeError, WakeWordDetector, strip_wake_phrase


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hey Jarvis, what time is it?", ("What time is it?", True)),
        ("hey, jarvis.", ("", True)),
        ("Hey Jarvis.", ("", True)),
        ("Jarvis turn it down", ("Turn it down", True)),
        ("So I said, hey Jarvis what's the weather", ("What's the weather", True)),
        ("Hey Jarvis, hey Jarvis, are you there?", ("Are you there?", True)),
        ("What time is it?", ("What time is it?", False)),
        ("Jarvisville is a town", ("Jarvisville is a town", False)),  # whole words only
    ],
)
def test_strip_wake_phrase(text, expected):
    assert strip_wake_phrase(text, "hey jarvis") == expected


@pytest.fixture(scope="module")
def detector():
    return WakeWordDetector("hey_jarvis")


def test_phrase_comes_from_the_model_name(detector):
    assert detector.phrase == "hey jarvis"


def test_silence_never_wakes_it(detector):
    detector.reset()
    frames = np.zeros((40, 512), dtype=np.float32)  # 1.3 s in VAD-sized frames
    assert not any(detector(f) for f in frames)
    assert detector.last_score < 0.1


def test_frames_of_any_size_are_regrouped_into_80_ms_chunks(detector):
    detector.reset()
    detector(np.zeros(CHUNK - 1, dtype=np.float32))
    assert len(detector._pending) == CHUNK - 1  # not enough for a chunk yet
    detector(np.zeros(2, dtype=np.float32))
    assert len(detector._pending) == 1


def test_unknown_model_lists_the_built_in_ones():
    with pytest.raises(WakeError, match="hey_jarvis"):
        WakeWordDetector("hey_fikiti")


def test_request_models_are_not_offered_as_wake_words():
    with pytest.raises(WakeError):
        WakeWordDetector("timer")

import numpy as np
import pytest

from fikiti.wake import CHUNK, Features, WakeError, WakeWordDetector, strip_wake_phrase


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hey Jarvis, what time is it?", ("What time is it?", True)),
        ("hey, jarvis.", ("", True)),
        ("Jarvis turn it down", ("Turn it down", True)),
        ("So I said, hey Jarvis what's the weather", ("What's the weather", True)),
        ("Hey Jarvis, hey Jarvis, are you there?", ("Are you there?", True)),
        ("What time is it?", ("What time is it?", False)),
        ("Jarvisville is a town", ("Jarvisville is a town", False)),  # whole words only
    ],
)
def test_strip_wake_phrase(text, expected):
    assert strip_wake_phrase(text, "hey jarvis") == expected


@pytest.mark.parametrize(
    "heard",  # what Moonshine really wrote for "Hey Fikiti, what time is it?" in different voices
    ["Hey Fikiti, what time is it?", "Hey, Fickety, what time is it?", "Hey, Fikidi, what time is it?",
     "Hey for Kitty, what time is it?", "Hey, fikerty, what time is it?", "Hey, Fikithi, what time is it?",
     "A fecity, what time is it?", "Hey, Fikety, what time is it?",
     "Heifiqity, what time is it?", "Heifiqi, what time is it?", "Heifiqidi, what time is it?"],
)
def test_misspellings_of_fikiti_are_stripped(heard):
    assert strip_wake_phrase(heard, "hey fikiti", woke=True) == ("What time is it?", True)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Fikitty, what time is it?", "What time is it?"),  # written by Moonshine in a follow-up
        ("Fickety, stop.", "Stop."),
        ("Fikitty.", ""),
        ("What time is it, Fikiti?", "What time is it?"),
        ("You can stop now, Fikiti.", "You can stop now."),
        ("Thanks Fikiti", "Thanks"),
    ],
)
def test_the_name_alone_in_a_follow_up(text, expected):
    assert strip_wake_phrase(text, "hey fikiti") == (expected, True)


@pytest.mark.parametrize("text", ["Facility managers, what do they do?", "Fidgety children, any advice?",
                                  "Fifty plus five", "Forget it.", "Fix it, please."])
def test_words_like_the_name_are_kept(text):
    assert strip_wake_phrase(text, "hey fikiti") == (text, False)


@pytest.mark.parametrize(
    "text",
    ["Hey there, how are you?", "Hey, what time is it?", "Hey, forget it.", "Hey, figure out twelve times nine.",
     "Hey kitty", "A fifty percent discount", "He fixed it", "Hi, can you feed the cat?", "A kitty", "OK, forget it"],
)
def test_similar_openings_are_kept_unless_the_detector_woke(text):
    assert strip_wake_phrase(text, "hey fikiti") == (text, False)


@pytest.mark.parametrize("text", ["Hey there, how are you?", "Hey, what time is it?", "What's the capital of Fiji?",
                                  "If I keep it in the fridge, how long does it last?", "Is the kitty hungry?",
                                  "Cancel the timer.", "Set the volume to 30%."])
def test_a_question_is_kept_whole_if_the_name_is_not_in_it(text):
    assert strip_wake_phrase(text, "hey fikiti", woke=True) == (text, False)


# ---------------------------------------------------------------- the detector


@pytest.fixture(scope="module")
def detector():
    return WakeWordDetector("hey_fikiti")


def noise(seconds, level, seed=0):
    return np.random.default_rng(seed).normal(0, level, int(seconds * 16_000)).astype(np.float32)


def test_the_phrase_comes_from_the_file_name(detector):
    assert detector.phrase == "hey fikiti"


def test_unknown_model_is_reported():
    with pytest.raises(WakeError, match="hey_fikiti"):
        WakeWordDetector("hey_nobody")


@pytest.mark.parametrize("level", [0.0, 0.0005, 0.01, 0.1])
def test_quiet_and_noise_do_not_wake_it(detector, level):
    detector.reset()
    assert not detector(noise(5, level))


def test_it_is_calm_right_after_a_reset(detector):
    # It used to start from a blank memory, which looked enough like the wake word to set it off.
    for seed in range(5):
        detector.reset()
        for frame in np.split(noise(16 * CHUNK / 16_000, 0.003, seed), 16):
            detector(frame)
            assert detector.last_score < 0.2


def test_a_reset_forgets_what_came_before():
    features, chunk = Features(), noise(0.08, 3000)
    first = features.add(chunk)
    for i in range(20):
        features.add(noise(0.08, 3000, seed=i))
    features.reset()
    assert np.array_equal(features.add(chunk), first)


def test_frames_can_be_any_size(detector):
    audio, scores = noise(2, 0.05), []
    for size in (512, 1280, 3000):
        detector.reset()
        for i in range(0, len(audio), size):
            detector(audio[i:i + size])
        scores.append(detector.last_score)
    assert scores[0] == scores[1] == scores[2]

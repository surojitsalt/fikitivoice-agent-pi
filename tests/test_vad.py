import numpy as np
import pytest

from fikiti.config import ListenConfig
from fikiti.vad import FRAME, FRAME_MS, Listener, SileroVAD, UtteranceDetector

# Probabilities used to script the detector: loud speech, a mid-word dip, quiet.
SPEECH, DIP, QUIET = 0.9, 0.4, 0.05


def frames_ms(ms: int) -> int:
    return ms // FRAME_MS


def run(detector: UtteranceDetector, probs: list[float]) -> list[np.ndarray]:
    """Feed one frame per probability; frame i is filled with the value i so we can see which frames came back."""
    out = []
    for i, p in enumerate(probs):
        if (utterance := detector.feed(np.full(FRAME, float(i), dtype=np.float32), p)) is not None:
            out.append(utterance)
    return out


def frame_ids(audio: np.ndarray) -> list[int]:
    return [int(audio[i]) for i in range(0, len(audio), FRAME)]


def make(**cfg) -> UtteranceDetector:
    defaults = dict(threshold=0.5, end_silence_ms=320, min_speech_ms=96, pre_roll_ms=64)  # 10, 3, 2 frames
    return UtteranceDetector(ListenConfig(**{**defaults, **cfg}), max_seconds=30)


def test_utterance_includes_lead_in_and_ends_after_quiet():
    probs = [QUIET] * 5 + [SPEECH] * 6 + [QUIET] * 10
    [utterance] = run(make(), probs)
    ids = frame_ids(utterance)
    assert ids[:3] == [3, 4, 5]  # two lead-in frames before speech started at frame 5
    assert 10 in ids  # all the speech
    assert ids[-1] == 13  # trailing quiet trimmed to 3 frames (~100 ms)


def test_nothing_is_returned_until_the_quiet_is_long_enough():
    detector = make()
    assert run(detector, [SPEECH] * 6 + [QUIET] * 9) == []
    assert detector.in_speech
    assert len(run(detector, [QUIET])) == 1
    assert not detector.in_speech


def test_brief_dips_do_not_end_speech():
    probs = [SPEECH] * 4 + [DIP] * 12 + [SPEECH] * 4 + [QUIET] * 10
    [utterance] = run(make(), probs)
    assert 19 in frame_ids(utterance)  # the speech after the dip is part of the same utterance


def test_short_bursts_are_ignored():
    detector = make(min_speech_ms=256)  # 8 frames
    assert run(detector, [SPEECH] * 3 + [QUIET] * 10) == []  # a cough
    assert len(run(detector, [SPEECH] * 9 + [QUIET] * 10)) == 1


def test_long_speech_is_cut_at_max_seconds():
    detector = UtteranceDetector(ListenConfig(), max_seconds=1.0)
    out = run(detector, [SPEECH] * frames_ms(2500))
    assert len(out) == 2
    assert all(len(u) <= frames_ms(1000) * FRAME + FRAME for u in out)


def test_reset_forgets_half_heard_speech():
    detector = make()
    run(detector, [SPEECH] * 5)
    detector.reset()
    assert not detector.in_speech
    assert run(detector, [QUIET] * 20) == []


# ---------------------------------------------------------------- Listener


class ScriptedStream:
    def __init__(self, frames):
        self.frames = list(frames)

    def read(self, timeout):
        if not self.frames:
            raise AssertionError("stream ran dry")
        return self.frames.pop(0)


class ScriptedVAD:
    def __init__(self, probs):
        self.probs = list(probs)
        self.resets = 0

    def __call__(self, frame):
        return self.probs.pop(0)

    def reset(self):
        self.resets += 1


def test_listener_reports_state_changes_and_returns_the_utterance():
    probs = [QUIET] * 3 + [SPEECH] * 10 + [QUIET] * 20
    frames = [np.full(FRAME, 0.01, dtype=np.float32) for _ in probs]
    frames.insert(2, None)  # a read that timed out is just skipped
    listener = Listener(ListenConfig(end_silence_ms=320), 30, ScriptedStream(frames), ScriptedVAD(probs))
    states = []
    audio = listener.next_utterance(states.append)
    assert states == ["hearing", "listening"]
    assert len(audio) > 5 * FRAME


def test_listener_warns_once_about_a_muted_microphone():
    n = frames_ms(1000) + 40
    probs = [QUIET] * n + [SPEECH] * 10 + [QUIET] * 30
    frames = [np.zeros(FRAME, dtype=np.float32)] * n + [np.full(FRAME, 0.01, dtype=np.float32)] * 40
    listener = Listener(ListenConfig(), 30, ScriptedStream(frames), ScriptedVAD(probs))
    states = []
    listener.next_utterance(states.append)
    assert states.count("muted") == 1


def test_listener_reset_also_resets_the_model():
    vad = ScriptedVAD([])
    listener = Listener(ListenConfig(), 30, ScriptedStream([]), vad)
    listener.reset()
    assert vad.resets == 1


# ---------------------------------------------------------------- SileroVAD (the real model, ~2 MB)


def test_silero_scores_silence_as_not_speech():
    vad = SileroVAD()
    probs = [vad(np.zeros(FRAME, dtype=np.float32)) for _ in range(10)]
    assert all(0.0 <= p < 0.1 for p in probs)


def test_silero_reset_makes_results_repeatable():
    rng = np.random.default_rng(0)
    frames = [(rng.standard_normal(FRAME) * 0.1).astype(np.float32) for _ in range(5)]
    vad = SileroVAD()
    first = [vad(f) for f in frames]
    vad.reset()
    assert [vad(f) for f in frames] == pytest.approx(first)

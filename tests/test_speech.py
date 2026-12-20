import threading
import time

import numpy as np

from fikiti.speech import Speaker

RATE = 100  # tiny sample rate: a 0.15 s pause is 15 samples


class FakeTTS:
    sample_rate = RATE

    def __init__(self, gate: threading.Event | None = None, fail_on: str | None = None):
        self.gate = gate
        self.fail_on = fail_on
        self.spoken: list[str] = []
        self.started = threading.Event()

    def synthesize(self, text: str) -> np.ndarray:
        self.started.set()
        if self.gate:
            self.gate.wait(5)
        if text == self.fail_on:
            raise RuntimeError("bad sentence")
        self.spoken.append(text)
        return np.full(len(text), float(len(self.spoken)), dtype=np.float32)


class FakePlayer:
    is_playing = False

    def __init__(self):
        self.clips: list[np.ndarray] = []
        self.stops = 0
        self.first_sound_at = None

    def play(self, samples):
        self.clips.append(samples)

    def stop(self):
        self.stops += 1

    def check(self):
        pass


def wait_idle(speaker: Speaker, timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while speaker.busy:
        assert time.monotonic() < deadline, "speaker never went idle"
        time.sleep(0.005)


# ---------------------------------------------------------------- Speaker


def test_speaks_sentences_in_order_with_a_pause_after_each():
    tts, player = FakeTTS(), FakePlayer()
    speaker = Speaker(tts, player, sentence_pause=0.15)
    for s in ("One.", "Two two.", "Three."):
        speaker.say(s)
    wait_idle(speaker)

    assert tts.spoken == ["One.", "Two two.", "Three."]
    assert [len(c) for c in player.clips] == [4 + 15, 8 + 15, 6 + 15]
    assert not player.clips[0][4:].any()  # trailing pause is silence
    speaker.close()


def test_pause_depends_on_how_the_chunk_ends():
    tts, player = FakeTTS(), FakePlayer()
    speaker = Speaker(tts, player, sentence_pause=0.15, clause_pause=0.05)
    for s in ('He said "go."', "Well,", "cut mid"):
        speaker.say(s)
    wait_idle(speaker)
    assert [len(c) - len(s) for c, s in zip(player.clips, tts.spoken)] == [15, 5, 0]
    speaker.close()


def test_markdown_is_cleaned_and_empty_text_skipped():
    tts, player = FakeTTS(), FakePlayer()
    speaker = Speaker(tts, player)
    speaker.say("**Hello** there 🎉")
    speaker.say("👍")
    wait_idle(speaker)
    assert tts.spoken == ["Hello there"]
    speaker.close()


def test_stop_drops_queued_and_in_progress_sentences():
    gate = threading.Event()
    tts, player = FakeTTS(gate=gate), FakePlayer()
    speaker = Speaker(tts, player)
    for s in ("First.", "Second.", "Third."):
        speaker.say(s)
    assert tts.started.wait(5)  # worker is stuck synthesizing "First."

    speaker.stop()
    gate.set()
    wait_idle(speaker)

    assert player.clips == []  # "First." finished synthesizing after stop, so it's discarded
    assert tts.spoken == ["First."]  # the others were never synthesized
    assert player.stops == 1

    speaker.say("After.")  # still usable after a stop
    wait_idle(speaker)
    assert tts.spoken[-1] == "After." and len(player.clips) == 1
    speaker.close()


def test_a_failing_sentence_does_not_stop_the_rest(capsys):
    tts, player = FakeTTS(fail_on="Bad."), FakePlayer()
    speaker = Speaker(tts, player)
    for s in ("Good.", "Bad.", "Fine."):
        speaker.say(s)
    wait_idle(speaker)

    assert tts.spoken == ["Good.", "Fine."]
    assert "speech error" in capsys.readouterr().err
    speaker.close()


def test_warm_up_runs_on_the_worker_thread():
    threads = []

    class ThreadRecordingTTS(FakeTTS):
        def synthesize(self, text):
            threads.append(threading.current_thread().name)
            return super().synthesize(text)

    speaker = Speaker(ThreadRecordingTTS(), FakePlayer(), warm_up=True)
    speaker.wait_ready()
    speaker.say("Real.")
    wait_idle(speaker)
    assert threads == ["fikiti-tts", "fikiti-tts"]  # warm-up and the real sentence share a thread
    speaker.close()


def test_warm_up_failure_is_raised_at_startup():
    speaker = Speaker(FakeTTS(fail_on="Hello."), FakePlayer(), warm_up=True)
    try:
        speaker.wait_ready()
    except RuntimeError as e:
        assert "bad sentence" in str(e)
    else:
        raise AssertionError("expected the warm-up error")
    finally:
        speaker.close()

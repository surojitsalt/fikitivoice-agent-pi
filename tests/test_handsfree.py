"""Hands-free conversations driven by scripted audio.

Each scripted frame says what the fakes should "hear" in it: its speech
probability, and whether the wake phrase ends in it.
"""

import numpy as np
import pytest

from fikiti.config import ListenConfig, WakeConfig
from fikiti.handsfree import HandsFree, is_stop_phrase, resolve_interrupt
from fikiti.stt import Transcript
from fikiti.vad import FRAME, FRAME_MS, Listener

SPEECH, QUIET = 0.9, 0.05


def speech(n=10, wake_at=None):
    return [(SPEECH, i == wake_at) for i in range(n)]


def quiet(n=20):
    return [(QUIET, False)] * n


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class ScriptedStream:
    """Plays scripted frames; each read advances the clock by one frame. Ends with Ctrl-C."""

    def __init__(self, script, clock):
        self.script = list(script)
        self.clock = clock
        self.events = []

    def read(self, timeout):
        if not self.script:
            raise KeyboardInterrupt
        self.clock.now += FRAME_MS / 1000
        prob, wake = self.script.pop(0)
        frame = np.full(FRAME, 0.01, dtype=np.float32)
        frame[0], frame[1] = prob, float(wake)
        return frame

    def pause(self):
        self.events.append("pause")

    def resume(self, delay=0.0):
        self.events.append(("resume", delay))


class FakeWake:
    phrase = "hey jarvis"

    def __call__(self, frame):
        return frame[1] == 1.0

    def reset(self):
        pass


class FakeSTT:
    sample_rate = 16_000

    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = 0

    def transcribe(self, audio):
        self.calls += 1
        return Transcript(self.texts.pop(0), "I didn't catch that.")


class FakeSession:
    def __init__(self):
        self.asked = []

    def stream_reply(self, text):
        self.asked.append(text)
        yield "Okay."


class FakeSpeaker:
    """Talks for `talk_frames` mic frames after each reply, unless stopped."""

    sample_rate = 24_000
    first_sound_at = None

    def __init__(self, stream, talk_frames=0):
        self.stream = stream
        self.talk_frames = talk_frames
        self.said, self.sounds, self.stops = [], 0, 0
        self._talk_until = None

    def start_turn(self):
        self._talk_until = len(self.stream.script) - self.talk_frames

    def say(self, text):
        self.said.append(text)

    @property
    def busy(self):
        return self._talk_until is not None and len(self.stream.script) > max(self._talk_until, 0)

    def wait(self):
        pass

    def stop(self):
        self.stops += 1
        self._talk_until = None

    def play_sound(self, samples):
        self.sounds += 1


def make(script, *texts, use_wake_word=True, interrupt="off", talk_frames=0, **wake_cfg):
    clock = Clock()
    stream = ScriptedStream(script, clock)
    listener = Listener(ListenConfig(end_silence_ms=320), 30, stream, vad=lambda frame: float(frame[0]))
    stt, session = FakeSTT(*texts), FakeSession()
    speaker = FakeSpeaker(stream, talk_frames)
    cfg = WakeConfig(**{"listen_seconds": 1.0, "follow_up_seconds": 2.0, **wake_cfg})
    hands_free = HandsFree(
        session, speaker, stt, listener, FakeWake(), cfg,
        use_wake_word=use_wake_word, interrupt=interrupt, resume_delay=0.3, verbose=False, clock=clock,
    )
    return hands_free, session, stt, speaker, stream


# ---------------------------------------------------------------- wake word


def test_question_in_the_same_breath_as_the_wake_word():
    hf, session, stt, speaker, _ = make(quiet(5) + speech(12, wake_at=5) + quiet(), "Hey Jarvis, what time is it?")
    assert hf.run() == 0
    assert session.asked == ["What time is it?"]
    assert speaker.sounds == 1  # the wake chime


def test_wake_word_alone_then_the_question():
    script = speech(10, wake_at=8) + quiet() + speech() + quiet()
    hf, session, stt, *_ = make(script, "What's the weather like?")
    hf.run()
    assert session.asked == ["What's the weather like?"]
    assert stt.calls == 1  # the wake word itself isn't transcribed, so it can't be misheard as a question


def test_speech_without_the_wake_word_is_ignored_while_asleep():
    hf, session, stt, *_ = make(quiet(5) + speech() + quiet())
    hf.run()
    assert stt.calls == 0 and session.asked == []


def test_follow_up_needs_no_wake_word_within_the_window():
    script = speech(10, wake_at=3) + quiet() + quiet(10) + speech() + quiet()  # follow-up ~1 s later
    hf, session, *_ = make(script, "Hey Jarvis, what's two plus two?", "And times three?")
    hf.run()
    assert session.asked == ["What's two plus two?", "And times three?"]


def test_after_the_follow_up_window_it_goes_back_to_sleep():
    script = speech(10, wake_at=3) + quiet() + quiet(80) + speech() + quiet()  # 2.6 s later: too late
    hf, session, stt, *_ = make(script, "Hey Jarvis, hello there.")
    hf.run()
    assert session.asked == ["Hello there."]
    assert stt.calls == 1  # the late speech wasn't even transcribed


def test_wake_word_alone_then_silence_goes_back_to_sleep():
    script = speech(10, wake_at=8) + quiet() + quiet(60) + speech() + quiet()
    hf, session, stt, *_ = make(script)
    hf.run()
    assert session.asked == [] and stt.calls == 0


def test_stop_phrase_ends_the_turn_without_asking_the_model():
    hf, session, *_ = make(speech(10, wake_at=3) + quiet(), "Hey Jarvis, never mind.")
    hf.run()
    assert session.asked == []


# ---------------------------------------------------------------- always listening


def test_without_wake_word_every_utterance_counts():
    script = speech() + quiet() + speech() + quiet()
    hf, session, _, _, stream = make(script, "First question", "Second question", use_wake_word=False)
    hf.run()
    assert session.asked == ["First question", "Second question"]
    assert stream.events == ["pause", ("resume", 0.3), "pause", ("resume", 0.3)]  # deaf while answering


def test_noise_is_not_sent_to_the_model():
    hf, session, *_ = make(speech() + quiet(), "", use_wake_word=False)
    hf.run()
    assert session.asked == []


# ---------------------------------------------------------------- interrupting


def test_interrupting_by_speech_captures_what_they_say():
    # Fikiti would talk for 60 frames; the user starts talking 5 frames in.
    script = speech() + quiet() + quiet(5) + speech() + quiet()
    hf, session, _, speaker, _ = make(script, "Tell me a long story", "Actually, what time is it?",
                                      use_wake_word=False, interrupt="speech", talk_frames=60)
    hf.run()
    assert speaker.stops == 1
    assert session.asked == ["Tell me a long story", "Actually, what time is it?"]


def test_a_cough_does_not_interrupt():
    script = speech() + quiet() + [(SPEECH, False)] * 2 + quiet(30)
    hf, session, _, speaker, _ = make(script, "Tell me a story", use_wake_word=False,
                                      interrupt="speech", talk_frames=40)
    hf.run()
    assert speaker.stops == 0


def test_interrupting_with_the_wake_word():
    # On speakers the mic hears Fikiti, so only the wake word interrupts; then the question follows.
    script = speech(10, wake_at=3) + quiet() + [(SPEECH, False)] * 5 + speech(3, wake_at=2) + quiet(5) + speech() + quiet()
    hf, session, _, speaker, _ = make(script, "Hey Jarvis, tell me a story", "What's the weather?",
                                      interrupt="wake_word", talk_frames=60)
    hf.run()
    assert speaker.stops == 1
    assert speaker.sounds == 2  # chime on waking, and again on the interruption
    assert session.asked == ["Tell me a story", "What's the weather?"]


def test_with_interrupt_off_the_mic_is_ignored_while_talking():
    script = speech() + quiet() + speech() + quiet()
    hf, session, _, speaker, stream = make(script, "One", "Two", use_wake_word=False, interrupt="off")
    hf.run()
    assert speaker.stops == 0
    assert "pause" in stream.events


# ---------------------------------------------------------------- helpers


@pytest.mark.parametrize(
    "mode, device, wake, expected",
    [
        ("auto", "USB Audio Device", True, "wake_word"),
        ("auto", "External Headphones", True, "speech"),
        ("auto", "bcm2835 Headphones: - (hw:0,0)", True, "wake_word"),  # the Pi's own socket: probably a speaker
        ("auto", "Someone's AirPods Pro", True, "speech"),
        ("auto", "LG UltraFine Display Audio", True, "wake_word"),  # unknown: assume it can hear itself
        ("auto", "USB Audio Device", False, "off"),
        ("speech", "USB Audio Device", True, "speech"),  # explicit choice wins
        ("off", "External Headphones", True, "off"),
    ],
)
def test_resolve_interrupt(mode, device, wake, expected):
    assert resolve_interrupt(mode, device, wake) == expected


@pytest.mark.parametrize(
    "text, expected",
    [("Stop.", True), ("No, stop!", True), ("Okay, never mind.", True), ("That's enough, thanks.", True),
     ("Nice, you can stop now.", True), ("Can you stop talking, please?", True), ("Stop, stop, stop!", True),
     ("I said be quiet.", True), ("Yes, you should stop.", True), ("That’ll be all, thank you.", True),
     ("Okay, go back to sleep now.", True),
     ("Thank you.", False), ("Stop the music and play jazz", False), ("What's a stop sign?", False),
     ("Can you stop the timer?", False), ("You can stop the timer now.", False), ("Good.", False), ("", False),
     ("Should you stop at a red light?", False), ("How can I stop now?", False), ("Nice, what can you do?", False),
     ("Is that all?", False), ("When did they stop?", False)],
)
def test_is_stop_phrase(text, expected):
    assert is_stop_phrase(text) is expected


def test_timer_alerts_are_not_heard_as_questions():
    # A timer goes off while Fikiti is listening: its own "Time's up!" must not be answered.
    script = speech() + quiet(30) + speech() + quiet()
    hf, session, stt, _, stream = make(script, "What's next on my list?", use_wake_word=False)
    alert_frames = {"left": 12}  # the alert (Fikiti's own voice) covers the first "utterance"

    def announcing():
        alert_frames["left"] -= 1
        return alert_frames["left"] > 0

    hf.announcing = announcing
    hf.run()
    assert stt.calls == 1
    assert session.asked == ["What's next on my list?"]


class FailingSTT(FakeSTT):
    """Raises for the first `failures` calls, as a speech recognition hiccup would."""

    def __init__(self, failures, *texts):
        super().__init__(*texts)
        self.failures = failures

    def transcribe(self, audio):
        if self.failures:
            self.failures -= 1
            self.calls += 1
            raise RuntimeError("Metal command buffer failed")
        return super().transcribe(audio)


def test_a_failing_turn_is_skipped_and_listening_goes_on(capsys):
    script = speech() + quiet() + speech() + quiet()
    hf, session, _, _, _ = make(script, use_wake_word=False)
    hf.stt = FailingSTT(1, "Second try works")
    assert hf.run() == 0
    assert session.asked == ["Second try works"]
    assert "Metal command buffer failed" in capsys.readouterr().err


def test_repeated_failures_end_the_session(capsys):
    script = (speech() + quiet()) * 4
    hf, session, *_ = make(script, use_wake_word=False)
    hf.stt = FailingSTT(3)
    assert hf.run() == 1
    assert "stopping after 3 failures in a row" in capsys.readouterr().err


def test_turns_are_logged(tmp_path):
    from fikiti.logs import TurnLog

    hf, *_ = make(speech() + quiet(), "What time is it?", use_wake_word=False)
    hf.turn_log = TurnLog(tmp_path / "turns.jsonl")
    hf.run()
    line = (tmp_path / "turns.jsonl").read_text()
    assert '"mode": "hands-free"' in line and '"audio_s"' in line and "What time" not in line  # no transcripts


def test_asked_to_stop_it_returns_promptly():
    hf, session, *_ = make(quiet(100) + speech() + quiet(), "Never heard", use_wake_word=False)
    hf.stop.set()
    assert hf.run() == 0
    assert session.asked == []


def test_asked_to_stop_while_talking_it_stops_talking():
    script = speech() + quiet() + quiet(60)
    hf, _, _, speaker, _ = make(script, "Tell me a story", use_wake_word=False, interrupt="speech", talk_frames=60)
    real_read = hf.stream.read

    def read_then_stop(timeout):
        frame = real_read(timeout)
        if speaker.busy:
            hf.stop.set()  # the web page switching modes mid-answer
        return frame

    hf.stream.read = read_then_stop
    assert hf.run() == 0
    assert speaker.stops >= 1


def test_what_was_heard_and_said_is_reported():
    events = []
    hf, *_ = make(speech() + quiet() + speech() + quiet(), "What time is it?", "Never mind.", use_wake_word=False)
    hf.on_event = lambda kind, text: events.append((kind, text))
    hf.run()
    assert events == [("heard", "What time is it?"), ("reply", "Okay."), ("heard", "Never mind.")]

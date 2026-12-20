import logging
import threading
import time

import pytest

from fikiti.config import Config
from fikiti.logs import TurnLog
from fikiti.menubar import Engine, Parts


class FakeSession:
    def __init__(self):
        self.history = []

    def reset(self):
        self.history.clear()


class FakeSpeaker:
    def __init__(self):
        self.talking, self.stops = False, 0

    def stop(self):
        self.stops += 1
        self.talking = False


class FakeTimers:
    cancelled = 0

    def cancel_all(self):
        FakeTimers.cancelled += 1
        return 0


class FakeMic:
    opened = closed = 0

    def __init__(self, sample_rate):
        pass

    def __enter__(self):
        FakeMic.opened += 1
        return self

    def __exit__(self, *exc):
        FakeMic.closed += 1


class FakeHandsFree:
    """Records how it was made; 'listens' until told to stop."""

    made: list = []
    exit_code = 0

    def __init__(self, session, speaker, stt, listener, wake, wake_cfg, **kwargs):
        self.speaker, self.kwargs = speaker, kwargs
        FakeHandsFree.made.append(self)

    def run(self):
        self.kwargs["status"].show("sleeping · say “hey jarvis”" if self.kwargs["use_wake_word"] else "listening…")
        if FakeHandsFree.exit_code:
            return FakeHandsFree.exit_code
        self.kwargs["stop"].wait(5)
        return 0


@pytest.fixture(autouse=True)
def reset_fakes():
    FakeHandsFree.made, FakeHandsFree.exit_code = [], 0
    FakeMic.opened = FakeMic.closed = 0
    FakeTimers.cancelled = 0


def make_parts(wake=True):
    return Parts(
        session=FakeSession(), speaker=FakeSpeaker(),
        stt=type("STT", (), {"sample_rate": 16_000})(),
        wake=type("Wake", (), {"phrase": "hey jarvis"})() if wake else None,
        skills=None, announcer=type("A", (), {"active": False})(), timers=FakeTimers(),
        turn_log=TurnLog(None), interrupt="wake_word",
    )


def make_engine(mode="wake", parts=None, loader=None):
    parts = parts or make_parts()
    return Engine(Config(), mode, loader=loader or (lambda: parts), hands_free=FakeHandsFree, mic=FakeMic,
                  vad=lambda: None), parts


def wait_for(condition, timeout=3):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def test_starts_listening_for_the_wake_word():
    engine, _ = make_engine()
    assert engine.state == "starting"
    engine.start()
    wait_for(lambda: engine.state == "sleeping")
    assert engine.describe() == "Sleeping · say “hey jarvis”"
    assert FakeHandsFree.made[0].kwargs["use_wake_word"] is True and FakeMic.opened == 1
    engine.shutdown()
    assert FakeMic.closed == 1 and FakeTimers.cancelled == 1


def test_switching_modes_restarts_listening():
    engine, _ = make_engine()
    engine.start()
    wait_for(lambda: engine.state == "sleeping")
    engine.set_mode("always")
    wait_for(lambda: engine.state == "listening")
    first, second = FakeHandsFree.made
    assert first.kwargs["stop"].is_set()  # the old loop was told to stop
    assert second.kwargs["use_wake_word"] is False
    engine.shutdown()


def test_paused_turns_the_microphone_off():
    engine, _ = make_engine()
    engine.start()
    wait_for(lambda: FakeMic.opened == 1)
    engine.set_mode("paused")
    assert engine.state == "paused" and "microphone is off" in engine.describe()
    assert FakeMic.closed == 1 and len(FakeHandsFree.made) == 1  # nothing listening
    engine.set_mode("wake")
    wait_for(lambda: FakeMic.opened == 2)
    engine.shutdown()


def test_starting_paused_opens_nothing():
    engine, _ = make_engine("paused")
    engine.start()
    assert engine.state == "paused" and FakeMic.opened == 0
    engine.shutdown()


def test_speech_can_be_turned_off_and_on():
    engine, parts = make_engine()
    engine.start()
    wait_for(lambda: len(FakeHandsFree.made) == 1)
    engine.set_speak(False)
    wait_for(lambda: len(FakeHandsFree.made) == 2)
    assert FakeHandsFree.made[1].speaker is None and engine.speak is False
    engine.set_speak(True)
    wait_for(lambda: len(FakeHandsFree.made) == 3)
    assert FakeHandsFree.made[2].speaker is parts.speaker
    engine.shutdown()


def test_speaking_state_and_stop_talking():
    engine, parts = make_engine()
    engine.start()
    wait_for(lambda: engine.state == "sleeping")
    parts.speaker.talking = True
    assert engine.state == "speaking"
    engine.stop_talking()
    assert engine.state == "sleeping"
    engine.shutdown()


def test_last_exchange_and_new_conversation():
    engine, parts = make_engine("paused")
    engine.start()
    assert engine.last_exchange is None
    parts.session.history += [{"role": "user", "content": "What time is it?"}, {"role": "assistant", "content": "It's 3 PM."}]
    assert engine.last_exchange == ("What time is it?", "It's 3 PM.")
    engine.new_conversation()
    assert engine.last_exchange is None


def test_a_failure_to_start_is_shown():
    def broken():
        raise RuntimeError("Ollama didn't answer")

    engine, _ = make_engine(loader=broken)
    engine.start()
    assert engine.state == "error" and engine.describe() == "Couldn't start: Ollama didn't answer"
    engine.set_mode("always")  # nothing to switch to: still the startup error
    assert engine.state == "error"


def test_without_a_wake_word_always_listening_still_works():
    engine, _ = make_engine(parts=make_parts(wake=False))
    engine.start()
    assert engine.state == "error" and "Always listening" in engine.describe()
    engine.set_mode("always")
    wait_for(lambda: engine.state == "listening")  # the error cleared with the fresh start
    engine.shutdown()


def test_repeated_listening_failures_are_shown():
    FakeHandsFree.exit_code = 1
    engine, _ = make_engine()
    engine.start()
    wait_for(lambda: engine.state == "error")
    assert "repeated errors" in engine.describe()


def test_state_changes_are_logged_once(caplog):
    engine, _ = make_engine("paused")
    with caplog.at_level(logging.INFO, logger="fikiti"):
        engine.log_state_change()
        engine.start()
        engine.log_state_change()
        engine.log_state_change()
    assert [r.getMessage() for r in caplog.records] == ["menu bar: starting", "menu bar: paused"]


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        make_engine("sometimes")


# ---------------------------------------------------------------- the rumps menu around it


def test_menu_draws_the_engine_state():
    rumps = pytest.importorskip("rumps")
    from fikiti.menubar_app import ICONS, FikitiMenu, shorten

    engine, parts = make_engine("paused")
    engine.start()
    menu = FikitiMenu(engine)
    menu.timer.stop()
    menu.refresh()
    assert menu.title == ICONS["paused"]
    assert menu.state_item.title == "Paused · the microphone is off"
    assert menu.mode_items["paused"].state == 1 and menu.mode_items["wake"].state == 0

    parts.session.history += [{"role": "user", "content": "Tell me a long story " * 5}, {"role": "assistant", "content": "Once upon a time."}]
    menu.refresh()
    assert menu.you_item.title.startswith("You: Tell me a long story") and menu.you_item.title.endswith("…")
    assert menu.reply_item.title == "Fikiti: Once upon a time."
    assert shorten("a   b\nc") == "a b c"


def test_speech_note_explains_silence():
    engine, parts = make_engine("paused")
    assert engine.speech_note is None  # still loading
    engine.start()
    assert engine.speech_note is None  # voice loaded and on
    engine.speak = False
    assert engine.speech_note == "Spoken replies are turned off."
    parts.speaker = None
    engine.speech_problem = "Kokoro file missing: /somewhere/models/kokoro-v1.0.onnx"
    assert engine.speech_note == "Spoken replies are off: Kokoro file missing: /somewhere/models/kokoro-v1.0.onnx"

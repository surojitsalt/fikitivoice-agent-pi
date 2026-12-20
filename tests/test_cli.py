import numpy as np
import pytest

from fikiti.cli import Mic, _chat_loop, _listen
from fikiti.stt import Transcript


class FakeRecorder:
    max_seconds = 60.0

    def __init__(self, fail_start=False, truncated=False):
        self.fail_start = fail_start
        self.truncated = truncated
        self.events = []

    def start(self):
        if self.fail_start:
            raise OSError("no input device")
        self.events.append("start")

    def stop(self):
        self.events.append("stop")
        return np.full(16_000, 0.05, dtype=np.float32)


class FakeSTT:
    sample_rate = 16_000

    def __init__(self, text="", problem=None):
        self.result = Transcript(text, problem)

    def transcribe(self, audio):
        return self.result


class FakeSession:
    def __init__(self):
        self.asked = []

    def stream_reply(self, text):
        self.asked.append(text)
        yield "Okay."

    def reset(self):
        pass


@pytest.fixture
def keys(monkeypatch):
    """Script what the user types: each item is one line (or an exception to raise)."""
    script = []

    def fake_input(prompt=""):
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr("builtins.input", fake_input)
    return script


def test_listen_records_until_enter_then_transcribes(keys, capsys):
    keys.append("")
    recorder = FakeRecorder()
    text, stopped, stt_seconds, audio_seconds = _listen(Mic(FakeSTT("Hello there"), recorder), verbose=False)
    assert text == "Hello there"
    assert stt_seconds >= 0
    assert recorder.events == ["start", "stop"]
    assert "you said › Hello there" in capsys.readouterr().out


def test_ctrl_c_while_listening_cancels(keys, capsys):
    keys.append(KeyboardInterrupt())
    recorder = FakeRecorder()
    assert _listen(Mic(FakeSTT("ignored"), recorder), verbose=False) is None
    assert recorder.events == ["start", "stop"]  # the mic is released
    assert "cancelled" in capsys.readouterr().out


def test_nothing_recognized_explains_why(keys, capsys):
    keys.append("")
    assert _listen(Mic(FakeSTT("", "I didn't catch that."), FakeRecorder()), verbose=False) is None
    assert "I didn't catch that." in capsys.readouterr().out


def test_microphone_that_wont_open_is_reported(capsys):
    assert _listen(Mic(FakeSTT("x"), FakeRecorder(fail_start=True)), verbose=False) is None
    assert "can't open the microphone" in capsys.readouterr().err


def test_long_recording_says_it_was_cut(keys, capsys):
    keys.append("")
    _listen(Mic(FakeSTT("Long story"), FakeRecorder(truncated=True)), verbose=False)
    assert "only the first 60 s" in capsys.readouterr().out


def test_chat_loop_sends_spoken_and_typed_messages(keys):
    keys.extend(["", "", "Typed question", "/quit"])  # Enter to talk, Enter to stop, then type
    session = FakeSession()
    assert _chat_loop(session, None, Mic(FakeSTT("Spoken question"), FakeRecorder()), verbose=False) == 0
    assert session.asked == ["Spoken question", "Typed question"]


def test_chat_loop_without_mic_ignores_empty_lines(keys):
    keys.extend(["", "Hi", "/quit"])
    session = FakeSession()
    assert _chat_loop(session, None, None, verbose=False) == 0
    assert session.asked == ["Hi"]

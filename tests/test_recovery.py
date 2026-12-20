"""Starting Ollama when it isn't running, and replies that fail part way."""

from types import SimpleNamespace

import pytest

from fikiti import llm
from fikiti.config import Config
from fikiti.llm import ModelNotFound, OllamaUnavailable, connect, is_local, start_ollama, wait_until_ready
from fikiti.ui import reply


@pytest.mark.parametrize(
    "host, local",
    [("http://localhost:11434", True), ("http://127.0.0.1:11434", True), ("localhost:11434", True),
     ("http://gpu-box.lan:11434", False)],
)
def test_is_local(host, local):
    assert is_local(host) is local


def test_start_ollama_prefers_the_app(tmp_path):
    ran = []
    app = tmp_path / "Ollama.app"
    app.mkdir()
    assert start_ollama(run=lambda cmd, **kw: ran.append(cmd), app=app) == "the Ollama app"
    assert ran == [["open", "-g", "-a", str(app)]]


def test_start_ollama_falls_back_to_the_command(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr("shutil.which", lambda name: "/usr/local/bin/ollama")
    how = start_ollama(popen=lambda cmd, **kw: started.append((cmd, kw["start_new_session"])), app=tmp_path / "none.app")
    assert how == "ollama serve" and started == [(["/usr/local/bin/ollama", "serve"], True)]


def test_start_ollama_when_not_installed(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    assert start_ollama(app=tmp_path / "none.app") is None


class FlakySession:
    """Unreachable for the first `failures` attempts."""

    def __init__(self, failures, then=None):
        self.failures, self.then, self.attempts = failures, then, 0

    def ensure_ready(self):
        self.attempts += 1
        if self.attempts <= self.failures:
            raise OllamaUnavailable("can't reach Ollama")
        if self.then:
            raise self.then


def test_wait_until_ready_retries():
    clock = [0.0]
    session = FlakySession(failures=3)
    assert wait_until_ready(session, timeout=10, sleep=lambda s: clock.__setitem__(0, clock[0] + s), clock=lambda: clock[0])
    assert session.attempts == 4


def test_wait_until_ready_gives_up():
    clock = [0.0]
    session = FlakySession(failures=1000)
    assert not wait_until_ready(session, timeout=2, sleep=lambda s: clock.__setitem__(0, clock[0] + s), clock=lambda: clock[0])


def test_wait_until_ready_passes_other_errors_on():
    with pytest.raises(ModelNotFound):
        wait_until_ready(FlakySession(failures=1, then=ModelNotFound("not pulled")), timeout=10, sleep=lambda s: None)


def test_connect_starts_ollama_when_it_is_down(monkeypatch, capsys):
    monkeypatch.setattr(llm, "start_ollama", lambda: "the Ollama app")
    monkeypatch.setattr(llm, "wait_until_ready", lambda session, timeout: True)
    assert connect(Config().llm, FlakySession(failures=1))
    assert "starting the Ollama app" in capsys.readouterr().out


def test_connect_does_not_start_a_remote_ollama(monkeypatch):
    cfg = Config()
    cfg.llm.host = "http://gpu-box.lan:11434"
    monkeypatch.setattr(llm, "start_ollama", lambda: pytest.fail("must not start anything"))
    with pytest.raises(OllamaUnavailable):
        connect(cfg.llm, FlakySession(failures=1))


def test_connect_respects_auto_start_off(monkeypatch):
    cfg = Config()
    cfg.llm.auto_start = False
    monkeypatch.setattr(llm, "start_ollama", lambda: pytest.fail("must not start anything"))
    with pytest.raises(OllamaUnavailable):
        connect(cfg.llm, FlakySession(failures=1))


# ---------------------------------------------------------------- a reply that fails


class FailingSession:
    def stream_reply(self, text):
        yield "Half an ans"
        raise OllamaUnavailable("Can't reach Ollama")


class FakeSpeaker:
    sample_rate, first_sound_at, busy = 24_000, None, False

    def __init__(self):
        self.said, self.stops = [], 0

    def start_turn(self):
        pass

    def say(self, text):
        self.said.append(text)

    def stop(self):
        self.stops += 1

    def wait(self):
        pass


def test_a_failed_reply_is_apologized_for_out_loud(capsys):
    speaker = FakeSpeaker()
    turn = reply(FailingSession(), speaker, "Tell me something", verbose=False)
    assert turn.error == "OllamaUnavailable"
    assert speaker.stops == 1  # the half-spoken answer is cut off
    assert speaker.said[-1] == "Sorry, I can't reach my language model right now."
    assert "Can't reach Ollama" in capsys.readouterr().err


def test_turn_records_timings_without_verbose():
    class Session:
        def stream_reply(self, text):
            yield "Hello there."

    turn = reply(Session(), None, "Hi", verbose=False, stt_seconds=0.15)
    record = turn.record()
    assert record["transcribe_ms"] == 150 and record["reply_chars"] == 12
    assert {"first_token_ms", "text_done_ms", "total_ms"} <= set(record)
    assert "skill" not in record and "error" not in record

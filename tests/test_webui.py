import http.client
import json
import threading
import time

import pytest

from fikiti.webui import MAX_MESSAGES, Conversation, DemoEngine, UIServer

TOKEN = "test-token"


class FakeEngine:
    def __init__(self):
        self.state, self.mode, self.speak, self.wake_phrase = "listening", "always", True, "hey jarvis"
        self.calls = []

    def describe(self):
        return f"Described {self.state}"

    def set_mode(self, mode):
        self.calls.append(("mode", mode))
        self.mode = mode

    def set_speak(self, on):
        self.calls.append(("speak", on))

    def stop_talking(self):
        self.calls.append(("stop",))

    def new_conversation(self):
        self.calls.append(("reset",))


@pytest.fixture
def server():
    conversation, engine = Conversation(), FakeEngine()
    srv = UIServer(0, engine, conversation, token=TOKEN)
    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    thread.start()
    yield srv, engine, conversation
    srv.shutdown()
    srv.server_close()


def call(srv, method, path, body=None, token=None, host=None):
    port = srv.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {"Host": host or f"127.0.0.1:{port}", "Content-Type": "application/json"}
    if token:
        headers["X-Fikiti-Token"] = token
    conn.request(method, path, body=json.dumps(body) if body is not None else None, headers=headers)
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, data, response


def wait_for(condition, timeout=3):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


# ---------------------------------------------------------------- the page and its protection


def test_page_is_served_with_its_token(server):
    srv, *_ = server
    status, body, response = call(srv, "GET", "/")
    assert status == 200 and response.getheader("Content-Type").startswith("text/html")
    page = body.decode()
    assert f'content="{TOKEN}"' in page and "{{TOKEN}}" not in page
    assert "default-src 'none'" in response.getheader("Content-Security-Policy")
    assert response.getheader("X-Frame-Options") == "DENY"


def test_localhost_by_name_works(server):
    srv, *_ = server
    assert call(srv, "GET", "/", host=f"localhost:{srv.server_address[1]}")[0] == 200


@pytest.mark.parametrize("method, path", [("GET", "/"), ("GET", f"/events?token={TOKEN}"), ("POST", "/api/stop")])
def test_other_hosts_are_refused(server, method, path):
    # A website that points its own domain at 127.0.0.1 ("DNS rebinding") sends its own Host header.
    srv, engine, _ = server
    assert call(srv, method, path, body={}, token=TOKEN, host="evil.example:8765")[0] == 403
    assert engine.calls == []


@pytest.mark.parametrize("token", [None, "wrong"])
def test_actions_need_the_token(server, token):
    srv, engine, _ = server
    assert call(srv, "POST", "/api/mode", {"mode": "paused"}, token=token)[0] == 403
    assert engine.calls == []


def test_unknown_paths(server):
    srv, *_ = server
    assert call(srv, "GET", "/secret")[0] == 404
    assert call(srv, "POST", "/api/nope", {}, token=TOKEN)[0] == 404


# ---------------------------------------------------------------- actions


def test_switching_mode(server):
    srv, engine, _ = server
    assert call(srv, "POST", "/api/mode", {"mode": "paused"}, token=TOKEN)[0] == 200
    wait_for(lambda: ("mode", "paused") in engine.calls)  # done in the background
    assert call(srv, "POST", "/api/mode", {"mode": "sometimes"}, token=TOKEN)[0] == 400


def test_stop_speak_and_reset(server):
    srv, engine, conversation = server
    conversation.add("user", "Hello")
    for path, body in (("/api/stop", {}), ("/api/speak", {"on": False}), ("/api/reset", {})):
        assert call(srv, "POST", path, body, token=TOKEN)[0] == 200
    wait_for(lambda: ("speak", False) in engine.calls)
    assert ("stop",) in engine.calls and ("reset",) in engine.calls
    assert conversation.messages == []


def test_bad_json_is_refused(server):
    srv, *_ = server
    port = srv.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("POST", "/api/mode", body="{not json", headers={"X-Fikiti-Token": TOKEN})
    assert conn.getresponse().status == 400


# ---------------------------------------------------------------- the event stream


class EventReader:
    def __init__(self, srv, token=TOKEN):
        port = srv.server_address[1]
        self.conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        self.conn.request("GET", f"/events?token={token}", headers={"Host": f"127.0.0.1:{port}"})
        self.response = self.conn.getresponse()

    def next(self, kind):
        """Read until the next event of this kind; return its data."""
        current = None
        while True:
            line = self.response.fp.readline().decode().rstrip("\n")
            if line.startswith("event: "):
                current = line[7:]
            elif line.startswith("data: ") and current == kind:
                return json.loads(line[6:])

    def close(self):
        self.conn.close()


def test_event_stream_needs_the_token(server):
    srv, *_ = server
    reader = EventReader(srv, token="wrong")
    assert reader.response.status == 403
    reader.close()


def test_event_stream_sends_state_history_and_updates(server):
    srv, engine, conversation = server
    conversation.add("user", "What time is it?")
    reader = EventReader(srv)
    assert reader.response.getheader("Content-Type") == "text/event-stream"
    state = reader.next("state")
    assert state == {"state": "listening", "label": "Described listening", "mode": "always", "speak": True,
                     "wakePhrase": "hey jarvis", "note": None, "demo": False}
    assert reader.next("message")["text"] == "What time is it?"  # history first

    conversation.add("assistant", "It's 3 PM.")
    message = reader.next("message")
    assert (message["role"], message["text"]) == ("assistant", "It's 3 PM.") and ":" in message["time"]

    engine.state = "hearing"
    assert reader.next("state")["state"] == "hearing"

    conversation.clear()
    assert reader.next("reset") == {}
    reader.close()


# ---------------------------------------------------------------- the conversation and the demo


def test_engine_events_become_messages():
    conversation = Conversation()
    for kind, text in (("heard", "Hi"), ("reply", "Hello!"), ("alert", "Time's up!"), ("other", "x"), ("heard", "")):
        conversation.on_event(kind, text)
    assert [(m["role"], m["text"]) for m in conversation.messages] == [
        ("user", "Hi"), ("assistant", "Hello!"), ("alert", "Time's up!")]
    assert [m["id"] for m in conversation.messages] == [1, 2, 3]


def test_conversation_keeps_the_latest_messages():
    conversation = Conversation()
    for i in range(MAX_MESSAGES + 5):
        conversation.add("user", str(i))
    assert len(conversation.messages) == MAX_MESSAGES and conversation.messages[-1]["text"] == str(MAX_MESSAGES + 4)


def test_demo_plays_a_conversation(monkeypatch):
    events = []
    demo = DemoEngine(lambda kind, text: events.append(kind))
    monkeypatch.setattr(demo, "SCRIPT", [(state, 0.01, event) for state, _, event in DemoEngine.SCRIPT])
    thread = threading.Thread(target=demo.start, daemon=True)
    thread.start()
    wait_for(lambda: events.count("reply") >= 2)
    demo.set_mode("paused")
    assert demo.state == "paused" and "microphone is off" in demo.describe()
    demo.shutdown()
    thread.join(2)
    assert not thread.is_alive()


def test_the_demo_says_it_has_no_voice():
    from fikiti.webui import engine_state

    state = engine_state(DemoEngine(lambda kind, text: None))
    assert state["demo"] is True and "no voice" in state["note"]

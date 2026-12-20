"""Fikiti in a browser window: a microphone that becomes an ear while you talk, and the conversation below.

`fikiti ui` serves one page on 127.0.0.1 and opens it. The page gets Fikiti's state and new
messages as Server-Sent Events, and sends small POSTs to switch mode, stop talking, or start
a new conversation. The microphone is used by this process, never by the browser.

Only that page may use the server: the Host header must be the loopback address (which stops
DNS-rebinding tricks), and the event stream and every POST need a random per-run token that
is written into the page and that other websites can't read.
"""

from __future__ import annotations

import json
import logging
import secrets
import threading
import time
import webbrowser
from collections.abc import Callable
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import parse_qs, urlparse

from .config import Config
from .skills.apps import has_display

log = logging.getLogger("fikiti")

DEFAULT_PORT = 8765
MODES = ("wake", "always", "paused")
MAX_MESSAGES = 500


class Conversation:
    """The messages the page shows, with a condition that wakes the event streams."""

    def __init__(self) -> None:
        self.messages: list[dict] = []
        self.generation = 0  # bumped when cleared, so open pages start over
        self.cond = threading.Condition()
        self._next_id = 1

    def add(self, role: str, text: str) -> None:
        with self.cond:
            self.messages.append({"id": self._next_id, "role": role, "text": text,
                                  "time": datetime.now().strftime("%H:%M")})
            self._next_id += 1
            del self.messages[:-MAX_MESSAGES]
            self.cond.notify_all()

    def clear(self) -> None:
        with self.cond:
            self.messages.clear()
            self.generation += 1
            self.cond.notify_all()

    def on_event(self, kind: str, text: str) -> None:
        """Engine events → chat messages."""
        role = {"heard": "user", "reply": "assistant", "alert": "alert"}.get(kind)
        if role and text:
            self.add(role, text)


def engine_state(engine) -> dict:
    return {
        "state": engine.state,
        "label": engine.describe(),
        "mode": engine.mode,
        "speak": engine.speak,
        "wakePhrase": engine.wake_phrase,
        "note": getattr(engine, "speech_note", None),  # e.g. why there's no voice
        "demo": getattr(engine, "demo", False),
    }


class UIServer(ThreadingHTTPServer):
    daemon_threads = True  # open event streams don't hold up quitting

    def __init__(self, port: int, engine, conversation: Conversation, token: str | None = None) -> None:
        self.engine = engine
        self.conversation = conversation
        self.token = token or secrets.token_urlsafe(24)
        template = files("fikiti").joinpath("web/index.html").read_text(encoding="utf-8")
        self.page = template.replace("{{TOKEN}}", self.token).encode("utf-8")
        super().__init__(("127.0.0.1", port), _Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/"


class _Handler(BaseHTTPRequestHandler):
    server: UIServer
    protocol_version = "HTTP/1.1"

    # ------------------------------------------------------------ routing

    def do_GET(self) -> None:
        if not self._host_ok():
            return
        url = urlparse(self.path)
        if url.path == "/":
            self._send(HTTPStatus.OK, self.server.page, "text/html; charset=utf-8")
        elif url.path == "/events":
            if parse_qs(url.query).get("token", [""])[0] != self.server.token:
                return self._send(HTTPStatus.FORBIDDEN, b"forbidden", "text/plain")
            self._events()
        else:
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    def do_POST(self) -> None:
        if not self._host_ok():
            return
        if self.headers.get("X-Fikiti-Token") != self.server.token:
            return self._send(HTTPStatus.FORBIDDEN, b"forbidden", "text/plain")
        try:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(min(length, 10_000)) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._send(HTTPStatus.BAD_REQUEST, b"bad request", "text/plain")

        engine, path = self.server.engine, urlparse(self.path).path
        if path == "/api/mode":
            mode = body.get("mode")
            if mode not in MODES:
                return self._send(HTTPStatus.BAD_REQUEST, b"unknown mode", "text/plain")
            _in_background(engine.set_mode, mode)  # waits for the listening thread: don't block the page
        elif path == "/api/speak":
            _in_background(engine.set_speak, bool(body.get("on")))
        elif path == "/api/stop":
            engine.stop_talking()
        elif path == "/api/reset":
            engine.new_conversation()
            self.server.conversation.clear()
        else:
            return self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
        self._send(HTTPStatus.OK, b'{"ok":true}', "application/json")

    # ------------------------------------------------------------ the event stream

    def _events(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        conv = self.server.conversation
        sent, generation, last_state, last_write = 0, None, None, 0.0
        try:
            while True:
                with conv.cond:
                    conv.cond.wait(timeout=0.2)  # woken by new messages; otherwise poll the state
                    if conv.generation != generation:
                        if generation is not None:
                            self._event("reset", {})
                        generation, sent = conv.generation, 0
                    new, sent = conv.messages[sent:], len(conv.messages)
                state = engine_state(self.server.engine)
                if state != last_state:  # state first, so a new page shows the right picture at once
                    self._event("state", state)
                    last_state = state
                for message in new:
                    self._event("message", message)
                if time.monotonic() - last_write > 15:
                    self.wfile.write(b": keep-alive\n\n")
                self.wfile.flush()
                last_write = time.monotonic()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page was closed or reloaded

    def _event(self, kind: str, data: dict) -> None:
        self.wfile.write(f"event: {kind}\ndata: {json.dumps(data)}\n\n".encode("utf-8"))

    # ------------------------------------------------------------ helpers

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        if host in ("127.0.0.1", "localhost"):
            return True
        self._send(HTTPStatus.FORBIDDEN, b"forbidden", "text/plain")
        return False

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                         "img-src data:; connect-src 'self'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args) -> None:
        log.debug("web ui: " + fmt, *args)


def _in_background(fn: Callable, *args) -> None:
    threading.Thread(target=fn, args=args, name="fikiti-ui-action", daemon=True).start()


# ---------------------------------------------------------------- demo


class DemoEngine:
    """Plays a scripted conversation, so the page can be tried without models or a microphone."""

    SCRIPT = [
        ("sleeping", 2.5, None),
        ("hearing", 2.0, None),
        ("thinking", 1.0, ("heard", "Hey Fikiti, what time is it?")),
        ("speaking", 2.5, ("reply", "It's 3:42 PM.")),
        ("listening", 2.0, None),
        ("hearing", 2.0, None),
        ("thinking", 1.0, ("heard", "And what's 15 times 23?")),
        ("speaking", 2.5, ("reply", "15 times 23 is 345.")),
        ("listening", 2.0, None),
        ("hearing", 2.5, None),
        ("thinking", 1.2, ("heard", "Why is the sky blue?")),
        ("speaking", 4.0, ("reply", "Sunlight scatters off the air, and blue light scatters the most, "
                                    "so the whole sky glows blue.")),
    ]
    demo = True
    speech_note = "Demo: a scripted conversation, with no voice and no microphone. Run `uv run fikiti ui` for the real thing."
    LABELS = {"sleeping": "Sleeping · say “hey fikiti”", "listening": "Listening…", "hearing": "Hearing you…",
              "thinking": "Thinking…", "speaking": "Speaking…", "paused": "Paused · the microphone is off"}

    def __init__(self, on_event: Callable[[str, str], None], mode: str = "wake") -> None:
        self.on_event = on_event
        self.mode, self.speak, self.wake_phrase = mode, True, "hey fikiti"
        self._step, self._skip = 0, threading.Event()
        self._stopped = threading.Event()

    @property
    def state(self) -> str:
        return "paused" if self.mode == "paused" else self.SCRIPT[self._step][0]

    def describe(self) -> str:
        return self.LABELS[self.state]

    def start(self) -> None:
        while not self._stopped.is_set():
            state, seconds, event = self.SCRIPT[self._step]
            if event and self.mode != "paused":
                self.on_event(*event)
            self._skip.wait(seconds)
            self._skip.clear()
            if self.mode != "paused":
                self._step = (self._step + 1) % len(self.SCRIPT)

    def set_mode(self, mode: str) -> None:
        self.mode = mode

    def set_speak(self, on: bool) -> None:
        self.speak = on

    def stop_talking(self) -> None:
        if self.state == "speaking":
            self._skip.set()

    def new_conversation(self) -> None:
        pass

    def shutdown(self) -> None:
        self._stopped.set()
        self._skip.set()


# ---------------------------------------------------------------- the command


def run(cfg: Config, mode: str = "wake", port: int = DEFAULT_PORT, open_browser: bool = True,
        demo: bool = False) -> int:
    conversation = Conversation()
    if demo:
        engine = DemoEngine(conversation.on_event, mode)
    else:
        from .engine import Engine

        engine = Engine(cfg, mode, on_event=conversation.on_event)
    try:
        server = UIServer(port, engine, conversation)
    except OSError as e:
        print(f"error: can't use port {port} ({e.strerror}). Is Fikiti's page already open? "
              f"Try http://127.0.0.1:{port}/ or pass --port.")
        return 1

    threading.Thread(target=engine.start, name="fikiti-load", daemon=True).start()
    print(f"Fikiti is at {server.url}  (Ctrl-C to quit)")
    if open_browser and has_display():  # without a desktop this could start a text browser in the terminal
        webbrowser.open(server.url)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
        engine.shutdown()
    return 0

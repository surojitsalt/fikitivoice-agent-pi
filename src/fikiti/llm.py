"""Streaming chat with a local Ollama model, with a rolling conversation history."""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

import httpx
import ollama

from .config import LLMConfig

log = logging.getLogger("fikiti")


class LLMError(RuntimeError):
    """Something went wrong talking to Ollama; the message is safe to show the user."""


class OllamaUnavailable(LLMError):
    pass


class ModelNotFound(LLMError):
    pass


@contextmanager
def _translate_errors(cfg: LLMConfig):
    try:
        yield
    # The non-streaming client raises ConnectionError; the streaming path leaks httpx errors.
    except (ConnectionError, httpx.TransportError) as e:
        raise OllamaUnavailable(
            f"Can't reach Ollama at {cfg.host}. Start it with `ollama serve` "
            "(or open the Ollama app) and try again."
        ) from e
    except ollama.ResponseError as e:
        if e.status_code == 404:
            raise ModelNotFound(
                f"Model {cfg.model!r} isn't installed. Run `ollama pull {cfg.model}`."
            ) from e
        raise LLMError(f"Ollama error: {e.error}") from e


OLLAMA_APP = Path("/Applications/Ollama.app")


def is_local(host: str) -> bool:
    return urlparse(host if "://" in host else f"http://{host}").hostname in ("localhost", "127.0.0.1", "::1")


def start_ollama(run=subprocess.run, popen=subprocess.Popen, app: Path = OLLAMA_APP) -> str | None:
    """Start the local Ollama server in the background. Returns how, or None if it isn't installed."""
    if app.exists():
        run(["open", "-g", "-a", str(app)], capture_output=True, timeout=10)  # -g: stay in the background
        return "the Ollama app"
    if exe := shutil.which("ollama"):
        popen([exe, "serve"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
              start_new_session=True)  # keeps running after Fikiti exits, like the app would
        return "ollama serve"
    return None


def wait_until_ready(session: "ChatSession", timeout: float, sleep=time.sleep, clock=time.monotonic) -> bool:
    """Retry ensure_ready() until Ollama answers. False on timeout; other errors are raised."""
    deadline = clock() + timeout
    while True:
        try:
            session.ensure_ready()
            return True
        except OllamaUnavailable:
            if clock() >= deadline:
                return False
            sleep(0.5)


def connect(cfg: LLMConfig, session: "ChatSession") -> bool:
    """Load the model, starting Ollama first if it isn't running and that's allowed."""
    try:
        session.ensure_ready()
        return True
    except OllamaUnavailable as e:
        if not (cfg.auto_start and is_local(cfg.host)):
            raise
        how = start_ollama()
        if how is None:
            raise OllamaUnavailable(f"{e} Ollama doesn't seem to be installed: get it from https://ollama.com.") from e
        print(flush=True)
        print(f"  Ollama isn't running, so starting {how}…", end=" ", flush=True)
        log.info("Ollama unreachable at %s; started %s", cfg.host, how)
        if wait_until_ready(session, timeout=30):
            return True
        print(flush=True)
        print(f"error: started {how}, but it didn't answer at {cfg.host} within 30 s.", file=sys.stderr)
        return False


class ChatSession:
    """One conversation with the model.

    History holds whole user/assistant turns and is trimmed to the most recent
    `max_history_turns`, which keeps prompts short and the 1B model focused.
    """

    def __init__(self, cfg: LLMConfig, client: ollama.Client | None = None) -> None:
        self.cfg = cfg
        self.client = client or ollama.Client(host=cfg.host)
        self.history: list[dict[str, str]] = []

    def ensure_ready(self) -> None:
        """Check the model is installed, then load it into memory so the first reply is fast."""
        with _translate_errors(self.cfg):
            self.client.show(self.cfg.model)
            # An empty message list loads the model without generating anything.
            self.client.chat(model=self.cfg.model, messages=[], keep_alive=self.cfg.keep_alive)

    def stream_reply(self, user_text: str) -> Iterator[str]:
        """Send `user_text` and yield the reply as it streams in.

        If the caller stops early (e.g. the user interrupts), whatever was already
        generated is kept in history so the conversation stays coherent. If nothing
        was generated, the question is dropped from history too.
        """
        self.history.append({"role": "user", "content": user_text})
        parts: list[str] = []
        try:
            with _translate_errors(self.cfg):
                stream = self.client.chat(
                    model=self.cfg.model,
                    messages=self.messages(),
                    stream=True,
                    keep_alive=self.cfg.keep_alive,
                    options={"temperature": self.cfg.temperature, "num_ctx": self.cfg.num_ctx},
                )
                try:
                    for chunk in stream:
                        text = chunk.message.content
                        if text:
                            parts.append(text)
                            yield text
                finally:
                    # Closing the HTTP stream makes Ollama stop generating right away.
                    if close := getattr(stream, "close", None):
                        close()
        finally:
            reply = "".join(parts).strip()
            if reply:
                self.history.append({"role": "assistant", "content": reply})
            else:
                self.history.pop()
            self._trim()

    def add_exchange(self, user_text: str, reply: str) -> None:
        """Record a turn answered without the model (by a skill), so follow-ups have context."""
        self.history += [{"role": "user", "content": user_text}, {"role": "assistant", "content": reply}]
        self._trim()

    def messages(self) -> list[dict[str, str]]:
        return [{"role": "system", "content": self.cfg.system_prompt}, *self.history]

    def reset(self) -> None:
        self.history.clear()

    def _trim(self) -> None:
        limit = max(self.cfg.max_history_turns, 0) * 2
        if len(self.history) > limit:
            self.history = self.history[len(self.history) - limit :]

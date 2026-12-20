"""The menu-bar app's engine: loads everything once, and runs hands-free mode on a worker thread.

Nothing here touches AppKit (that's menubar_app.py), so it can be tested on its own.
The menu only reads `state`, `describe()` and `last_exchange`, and calls the methods.
"""

from __future__ import annotations

import logging
import threading
from contextlib import ExitStack
from dataclasses import dataclass

from .audio import MicStream, output_device_name
from .config import Config
from .handsfree import HandsFree, resolve_interrupt
from .llm import ChatSession, connect
from .logs import TurnLog, setup_logging
from .skills import Skills, default_skills
from .skills.timers import Timers
from .speech import Speaker, open_speaker
from .stt import WhisperSTT
from .ui import Announcer
from .vad import Listener, SileroVAD
from .wake import WakeWordDetector

log = logging.getLogger("fikiti")

MODES = ("wake", "always", "paused")
STATES = ("starting", "switching", "sleeping", "listening", "hearing", "thinking", "speaking", "paused", "error")


@dataclass
class Parts:
    """Everything that's slow to load, loaded once."""

    session: ChatSession
    speaker: Speaker | None
    stt: WhisperSTT
    wake: WakeWordDetector | None
    skills: Skills | None
    announcer: Announcer
    timers: Timers
    turn_log: TurnLog
    interrupt: str


class MenuStatus:
    """Stands in for the terminal status line, keeping the latest text for the menu to show."""

    def __init__(self) -> None:
        self.text: str | None = None

    def show(self, text: str) -> None:
        self.text = text

    def clear(self) -> None:
        self.text = None


class Engine:
    def __init__(self, cfg: Config, mode: str = "wake", *, loader=None, hands_free=HandsFree, mic=MicStream,
                 vad=SileroVAD, on_event=None) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.cfg = cfg
        self.mode = mode
        self.speak = True
        self.parts: Parts | None = None
        self.error: str | None = None
        self.speech_problem: str | None = None  # why the voice couldn't be loaded, if it couldn't
        self.status = MenuStatus()
        # Told ("heard" | "reply" | "alert", text) as the conversation happens.
        self.on_event = on_event or (lambda kind, text: None)
        self._load = loader or self._load_parts
        self._make_hands_free, self._make_mic, self._make_vad = hands_free, mic, vad
        self._lock = threading.Lock()  # one mode change at a time
        self._stack = ExitStack()
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        self._switching = False
        self._logged_state: str | None = None
        self._shut_down = False

    # ------------------------------------------------------------ what the menu calls

    def start(self) -> None:
        """Load the models (slow), then start listening. Run it on a background thread."""
        try:
            self.parts = self._load()
        except Exception as e:
            log.exception("menu bar: couldn't start")
            self.error = f"Couldn't start: {e}"
            return
        if self.parts.speaker is None:
            self.speak = False
        with self._lock:
            self._start_worker()

    def set_mode(self, mode: str) -> None:
        """Switch between the wake word, always listening, and paused. Blocks for up to a few seconds."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self._restart(lambda: setattr(self, "mode", mode))

    def set_speak(self, on: bool) -> None:
        if self.parts is None or self.parts.speaker is None:
            return
        self._restart(lambda: setattr(self, "speak", on))

    def stop_talking(self) -> None:
        if self.parts and self.parts.speaker:
            self.parts.speaker.stop()

    def new_conversation(self) -> None:
        if self.parts:
            self.parts.session.reset()

    def shutdown(self) -> None:
        """Stop listening, cancel timers, close the audio devices. Safe to call more than once."""
        if self._shut_down:
            return
        self._shut_down = True
        log.info("menu bar: shutting down")
        with self._lock:
            self._stop_worker()
        if self.parts:
            self.parts.timers.cancel_all()
        self._stack.close()

    # ------------------------------------------------------------ what the menu shows

    @property
    def state(self) -> str:
        if self.error:
            return "error"
        if self.parts is None:
            return "starting"
        if self._switching:
            return "switching"
        if self.mode == "paused":
            return "paused"
        if self.parts.speaker is not None and self.parts.speaker.talking:
            return "speaking"
        text = self.status.text or ""
        for state in ("sleeping", "listening", "hearing", "thinking"):
            if text.startswith(state):
                return state
        return "thinking"  # the status is cleared while a reply streams in

    def describe(self) -> str:
        state = self.state
        if state == "error":
            return self.error
        if state == "sleeping" and self.parts and self.parts.wake:
            return f"Sleeping · say “{self.parts.wake.phrase}”"
        return {
            "starting": "Starting… (loading models)",
            "switching": "Switching…",
            "listening": "Listening…",
            "hearing": "Hearing you…",
            "thinking": "Thinking…",
            "speaking": "Speaking…",
            "paused": "Paused · the microphone is off",
        }.get(state, state)

    @property
    def speech_note(self) -> str | None:
        """Why replies won't be heard, if they won't: shown on screen so silence isn't a mystery."""
        if self.parts is None:
            return None
        if self.parts.speaker is None:
            return f"Spoken replies are off: {self.speech_problem or 'the voice could not be loaded'}"
        if not self.speak:
            return "Spoken replies are turned off."
        return None

    @property
    def wake_phrase(self) -> str | None:
        return self.parts.wake.phrase if self.parts and self.parts.wake else None

    @property
    def last_exchange(self) -> tuple[str, str] | None:
        history = self.parts.session.history if self.parts else []
        if len(history) >= 2 and history[-1]["role"] == "assistant" and history[-2]["role"] == "user":
            return history[-2]["content"], history[-1]["content"]
        return None

    def log_state_change(self) -> None:
        state = self.state
        if state != self._logged_state:
            log.info("menu bar: %s", state)
            self._logged_state = state

    # ------------------------------------------------------------ the worker

    def _restart(self, change) -> None:
        with self._lock:
            self._switching = True
            try:
                self._stop_worker()
                change()
                if self.parts is not None:
                    self.error = None  # a fresh start (a failure to load at startup stays, though)
                self._start_worker()
            finally:
                self._switching = False

    def _start_worker(self) -> None:
        if self.parts is None or self.mode == "paused" or self.error:
            return
        if self.mode == "wake" and self.parts.wake is None:
            self.error = "The wake word couldn't be loaded (see the log). Try “Always listening”."
            return
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._listen, args=(self._stop,), name="fikiti-listen", daemon=True)
        self._worker.start()

    def _stop_worker(self) -> None:
        if self._worker is None:
            return
        self._stop.set()
        self.stop_talking()
        self._worker.join(timeout=15)
        if self._worker.is_alive():
            log.warning("menu bar: the listening thread didn't stop within 15 s")
        self._worker = None
        self.status.clear()

    def _listen(self, stop: threading.Event) -> None:
        p = self.parts
        try:
            with self._make_mic(p.stt.sample_rate) as stream:  # closed again when paused: the mic light goes off
                listener = Listener(self.cfg.listen, self.cfg.stt.max_seconds, stream, self._make_vad())
                hands_free = self._make_hands_free(
                    p.session, p.speaker if self.speak else None, p.stt, listener, p.wake, self.cfg.wake,
                    use_wake_word=self.mode == "wake",
                    interrupt=p.interrupt,
                    resume_delay=self.cfg.listen.resume_delay_ms / 1000,
                    verbose=False,
                    skills=p.skills,
                    announcing=lambda: p.announcer.active,
                    turn_log=p.turn_log,
                    status=self.status,
                    stop=stop,
                    on_event=self.on_event,
                )
                if hands_free.run() != 0 and not stop.is_set():
                    self.error = "Listening stopped after repeated errors (see the log)."
        except Exception as e:
            log.exception("menu bar: listening failed")
            if not stop.is_set():
                self.error = f"Listening failed: {e}"

    def _load_parts(self) -> Parts:
        cfg = self.cfg
        setup_logging(cfg.log)
        log.info("menu bar: starting in %s mode", self.mode)
        session = ChatSession(cfg.llm)
        if not connect(cfg.llm, session):
            raise RuntimeError(f"Ollama didn't answer at {cfg.llm.host}")

        speaker = None
        try:
            speaker = self._stack.enter_context(open_speaker(cfg.tts))
        except Exception as e:
            log.warning("menu bar: speech is off: %s", e)
            self.speech_problem = str(e)
        stt = WhisperSTT(cfg.stt)
        stt.warm_up()
        wake = None
        try:
            wake = WakeWordDetector(cfg.wake.model, cfg.wake.threshold)
        except Exception as e:
            log.warning("menu bar: no wake word: %s", e)

        announcer = Announcer(speaker, on_alert=lambda message: self.on_event("alert", message))
        timers = Timers(announcer)
        interrupt = resolve_interrupt(cfg.listen.interrupt, output_device_name(), wake_available=wake is not None)
        return Parts(session, speaker, stt, wake, default_skills(timers), announcer, timers,
                     TurnLog.from_config(cfg.log), interrupt)

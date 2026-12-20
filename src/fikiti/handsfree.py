"""Hands-free conversation: the wake word, a follow-up window, and interrupting by voice."""

from __future__ import annotations

import logging
import re
import sys
import threading
import time
from collections.abc import Callable

import numpy as np

from .audio import chime
from .config import WakeConfig
from .llm import ChatSession
from .skills import Skills
from .speech import Speaker
from .stt import SILENT_MIC_HELP, MoonshineSTT
from .logs import TurnLog
from .ui import StatusLine, Turn, reply
from .vad import Listener
from .wake import WakeWordDetector, strip_wake_phrase

log = logging.getLogger("fikiti")
MAX_FAILURES_IN_A_ROW = 3
# The wake phrase is noticed up to about 0.25 s after it ends. If speech goes on for less than
# this after that, it was the phrase alone (utterances also keep about 0.1 s of trailing quiet).
PHRASE_ALONE_SECONDS = 0.3


class Stopped(Exception):
    """Raised inside the loop when asked to stop (the web page switching modes, or quitting)."""

HEADPHONE_HINTS = ("headphone", "airpods", "earpods", "buds", "headset")

# Said on their own (after removing filler words), these end the turn instead of going to the model.
# "Stop", however politely: "Nice, you can stop now." It has to be the whole sentence, so that
# "stop the timer" and "should you stop at a red light" are still commands and questions.
_STOP = (r"(?:stop(?: it| that| there| talking| listening)?|cancel(?: that)?|never ?mind|forget (?:about )?it|be quiet"
         r"|quiet|shut up|enough|that's enough|that's all|that(?:'ll| will) be all|nothing|go (?:back )?to sleep)")
_ASIDE = (r"(?:okay|ok|oh|um|uh|no|yes|yeah|nice|great|good|cool|perfect|fine|right|all right|alright|well|thanks|thank you"
          r"|please|just|now|then|for now|fikiti)")
_ASKING = r"(?:(?:you|we) (?:can|could|may|should|must)|(?:can|could|will|would) you|i (?:want|need) you to|i'd like you to|i said)"
_STOP_SENTENCE = re.compile(rf"(?:{_ASIDE} )*(?:{_ASKING} )?(?:{_ASIDE} )*{_STOP}(?: {_STOP}| {_ASIDE})*")


def resolve_interrupt(mode: str, output_device: str, wake_available: bool) -> str:
    """Turn the configured interrupt mode into "speech", "wake_word" or "off".

    "auto" picks speech only when the output looks like headphones: through
    speakers the mic hears Fikiti, and it would keep interrupting itself.
    The Pi's own headphone socket ("bcm2835 Headphones") doesn't count, because
    what's plugged into it is usually a speaker.
    """
    if mode == "auto":
        name = output_device.lower()
        headphones = any(h in name for h in HEADPHONE_HINTS) and "bcm2835" not in name
        mode = "speech" if headphones else "wake_word"
    if mode == "wake_word" and not wake_available:
        return "off"
    return mode


def is_stop_phrase(text: str) -> bool:
    words = re.sub(r"[^a-z' ]", " ", text.lower().replace("’", "'")).split()
    return bool(_STOP_SENTENCE.fullmatch(" ".join(words)))


class HandsFree:
    """Listen, answer, repeat, with no keys involved.

    With `use_wake_word`, Fikiti sleeps until it hears the wake phrase, and after
    each answer keeps listening for `follow_up_seconds` so a follow-up question
    needs no wake word. Without it, Fikiti is always listening.

    `interrupt` ("speech", "wake_word" or "off") is how you can cut Fikiti off
    while it talks. Otherwise the mic is ignored while it thinks and talks.
    """

    def __init__(
        self,
        session: ChatSession,
        speaker: Speaker | None,
        stt: MoonshineSTT,
        listener: Listener,
        wake: WakeWordDetector | None,
        wake_cfg: WakeConfig,
        *,
        use_wake_word: bool,
        interrupt: str,
        resume_delay: float,
        verbose: bool,
        skills: Skills | None = None,
        announcing: Callable[[], bool] = lambda: False,
        turn_log: TurnLog | None = None,
        status=None,
        stop: threading.Event | None = None,
        on_event: Callable[[str, str], None] | None = None,
        clock=time.perf_counter,
    ) -> None:
        if use_wake_word and wake is None:
            raise ValueError("use_wake_word needs a wake word detector")
        self.session = session
        self.speaker = speaker
        self.stt = stt
        self.listener = listener
        self.stream = listener.stream
        self.wake = wake
        self.wake_cfg = wake_cfg
        self.use_wake_word = use_wake_word
        # Interrupting needs something to interrupt, and a wake word needs a detector.
        if speaker is None or (interrupt == "wake_word" and wake is None):
            interrupt = "off"
        self.interrupt = interrupt
        self.resume_delay = resume_delay
        self.verbose = verbose
        self.skills = skills
        self.announcing = announcing  # a timer alert is being spoken: don't listen to it
        self.turn_log = turn_log or TurnLog(None)
        self.clock = clock
        self.status = status if status is not None else StatusLine()  # anything with show(text) / clear()
        self.stop = stop or threading.Event()  # set it to end run() within about 0.1 s
        # Told ("heard", what you said) and ("reply", what Fikiti said back), e.g. for the web page.
        self.on_event = on_event or (lambda kind, text: None)
        self._awake = not use_wake_word  # whether speech counts right now (drives the status line)

    # ------------------------------------------------------------ main loop

    def run(self) -> int:
        self._print_intro()
        awake = not self.use_wake_word
        listen_until: float | None = None  # while awake in wake-word mode: when to go back to sleep
        failures = 0
        while True:
            try:
                utterance, woke = self._hear(need_wake=not awake, until=listen_until)
                if utterance is None:  # nobody spoke in time: back to sleep
                    awake, listen_until = not self.use_wake_word, None
                    continue
                awake, listen_until = self._turn(utterance, woke, awake, listen_until)
                failures = 0
            except (KeyboardInterrupt, Stopped):
                self.status.clear()
                print()
                return 0
            except Exception as e:
                # One bad turn (a speech recognition hiccup, say) shouldn't end the session; a run of them should.
                failures += 1
                log.exception("hands-free turn failed")
                self.status.clear()
                print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
                if failures >= MAX_FAILURES_IN_A_ROW:
                    print(f"error: stopping after {failures} failures in a row; details are in the log.",
                          file=sys.stderr)
                    return 1
                self._resume_listening(self.resume_delay)

    def _turn(self, utterance: np.ndarray, woke: bool, awake: bool, listen_until: float | None):
        """Transcribe and answer one utterance. Returns the new (awake, listen_until)."""
        heard_at = self.clock()
        self.stream.pause()
        self.status.show("thinking…")
        result = self.stt.transcribe(utterance)
        stt_seconds = self.clock() - heard_at
        self.status.clear()

        text, said_wake = result.text, False
        if text and self.wake is not None:
            text, said_wake = strip_wake_phrase(text, self.wake.phrase, woke)
        if not text:
            if woke or said_wake:  # just the wake phrase: now wait for the question
                awake, listen_until = True, self.clock() + self.wake_cfg.listen_seconds
            elif self.verbose:
                print(f"  (ignored a sound: {result.problem or 'nothing after the wake word'})")
            self._resume_listening(self.resume_delay)
            return awake, listen_until

        print(f"you said › {text}")
        self.on_event("heard", text)
        if is_stop_phrase(text):
            print("  (okay)\n")
            self._resume_listening(self.resume_delay)
            return not self.use_wake_word, None
        audio_seconds = len(utterance) / self.stt.sample_rate
        if self.verbose:
            print(f"  ({audio_seconds:.1f} s of audio; end of speech detected "
                  f"after {self.listener.detector.cfg.end_silence_ms} ms of quiet)")

        turn = self._respond(text, heard_at, stt_seconds)
        if turn.reply_text:
            self.on_event("reply", turn.reply_text)
        self.turn_log.write(mode="wake" if self.use_wake_word else "hands-free",
                            audio_s=round(audio_seconds, 2), **turn.record())
        if turn.reason == "speech":  # they're already talking: keep collecting what they say
            return True, None
        if turn.reason == "wake":
            return True, (self.clock() + self.wake_cfg.listen_seconds if self.use_wake_word else None)
        return True, (self.clock() + self.wake_cfg.follow_up_seconds if self.use_wake_word else None)

    # ------------------------------------------------------------ listening

    def _hear(self, need_wake: bool, until: float | None) -> tuple[np.ndarray | None, bool]:
        """Collect the next utterance that counts.

        need_wake: only an utterance during which the wake phrase is heard counts.
            Speech is tracked all along, so "Hey Fikiti, what time is it?" in one
            breath comes back whole (the phrase is stripped from the transcript).
        until: return (None, False) if no speech has started by then.
        The wake phrase on its own isn't returned: the question that follows it is.
        Returns (audio, whether the wake phrase was heard in it).
        """
        woke = False
        woke_after = 0.0  # seconds into the utterance when the wake phrase was noticed
        deaf_until = 0.0
        self._awake = not need_wake
        already_talking = self._awake and self.listener.detector.in_speech  # e.g. they interrupted Fikiti
        self.status.show("hearing you…" if already_talking else self._idle_text())
        while True:
            if self.stop.is_set():
                raise Stopped
            if until is not None and not self.listener.detector.in_speech and self.clock() >= until:
                return None, False
            frame = self.stream.read(timeout=0.1)
            if frame is None:
                continue
            if self.announcing():  # Fikiti is announcing a timer: that's its own voice, not you
                self.listener.reset()
                deaf_until = self.clock() + self.resume_delay
                continue
            if self.clock() < deaf_until:
                continue
            if need_wake and not woke and self.wake(frame):
                woke = self._awake = True
                self._on_wake()
                woke_after = self.listener.detector.seconds
                if not self.listener.detector.in_speech:  # the phrase alone: wait a while for the question
                    until = self.clock() + self.wake_cfg.listen_seconds
                    woke = need_wake = False
            utterance = self.listener.step(frame, self._on_state)
            if utterance is None:
                continue
            if woke and len(utterance) / self.stt.sample_rate - woke_after < PHRASE_ALONE_SECONDS:
                until = self.clock() + self.wake_cfg.listen_seconds  # the phrase alone, as above
                woke = need_wake = False
            elif woke or not need_wake:
                return utterance, woke

    def _on_wake(self) -> None:
        self.status.show("listening…")
        if self.speaker is not None and self.wake_cfg.chime:
            self.speaker.play_sound(chime(self.speaker.sample_rate))

    def _on_state(self, state: str) -> None:
        if state == "muted":
            self.status.clear()
            print(f"warning: {SILENT_MIC_HELP}", file=sys.stderr)
            self.status.show(self._idle_text())
        elif self._awake:
            self.status.show("hearing you…" if state == "hearing" else "listening…")

    def _idle_text(self) -> str:
        return "listening…" if self._awake else f"sleeping · say “{self.wake.phrase}”"

    def _resume_listening(self, delay: float) -> None:
        self.listener.reset()
        if self.wake is not None:
            self.wake.reset()
        self.stream.resume(delay=delay)

    # ------------------------------------------------------------ answering

    def _respond(self, text: str, heard_at: float, stt_seconds: float) -> Turn:
        wait = None
        if self.interrupt != "off":
            self._resume_listening(0.0)  # keep listening while Fikiti talks
            wait = self._watch_for_interruption
        turn = reply(self.session, self.speaker, text, self.verbose,
                     started=heard_at, stt_seconds=stt_seconds, wait=wait, skills=self.skills)
        reason = turn.reason
        print()
        if reason == "speech":
            pass  # the detector already holds the start of what they're saying
        elif reason == "wake":
            self.listener.reset()  # fresh start for the question that follows the wake word
            self._on_wake()
        else:
            # Ignore the tail of Fikiti's own voice before listening again.
            self._resume_listening(self.resume_delay)
        return turn

    def _watch_for_interruption(self, speaker: Speaker) -> str | None:
        """Wait for speech to finish, stopping it if the user interrupts. Returns how they did."""
        while speaker.busy:
            if self.stop.is_set():
                speaker.stop()
                return "stopped"
            frame = self.stream.read(timeout=0.02)
            if frame is None:
                continue
            if self.interrupt == "wake_word":
                if self.wake(frame):
                    speaker.stop()
                    return "wake"
            else:
                self.listener.step(frame)
                if self.listener.detector.heard_speech:
                    speaker.stop()
                    return "speech"
        return None

    # ------------------------------------------------------------ help

    def _print_intro(self) -> None:
        if self.use_wake_word:
            print(f"Say “{self.wake.phrase}” to wake Fikiti, then ask. For {self.wake_cfg.follow_up_seconds:.0f} s "
                  "after each answer, follow-ups don't need the wake word.")
        else:
            print("Hands-free: just talk, and pause when you're done.")
        how = {
            "speech": "just start talking",
            "wake_word": f"say “{self.wake.phrase if self.wake else ''}”",
            "off": "press Ctrl-C",
        }[self.interrupt]
        print(f"To interrupt Fikiti while it talks, {how}. Say “stop” to end a turn. Ctrl-C while listening quits.\n")

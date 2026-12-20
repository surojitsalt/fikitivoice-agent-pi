"""Terminal output shared by every chat mode: one spoken reply, and a status line."""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from .llm import ChatSession, LLMError
from .skills import Skills
from .speech import Speaker
from .text import SentenceChunker

log = logging.getLogger("fikiti")


@dataclass
class Turn:
    """What happened in one reply, for the timing log."""

    reason: str | None = None  # "speech"/"wake" (interrupted), "stopped" (Ctrl-C), or None
    skill: str | None = None
    error: str | None = None
    transcribe_ms: float | None = None
    first_token_ms: float | None = None
    text_done_ms: float | None = None
    first_audio_ms: float | None = None
    total_ms: float | None = None
    reply_chars: int = 0
    reply_text: str = ""  # what Fikiti said; for showing on screen, never written to the timing log

    def record(self) -> dict:
        return {k: (round(v) if isinstance(v, float) else v) for k, v in asdict(self).items()
                if v is not None and k != "reply_text"}


# Said aloud when the model fails mid-conversation, so a voice user isn't left in silence.
_SPOKEN_ERRORS = {
    "OllamaUnavailable": "Sorry, I can't reach my language model right now.",
    "ModelNotFound": "Sorry, my language model isn't installed.",
}


def reply(
    session: ChatSession,
    speaker: Speaker | None,
    text: str,
    verbose: bool,
    started: float | None = None,
    stt_seconds: float | None = None,
    wait: Callable[[Speaker], str | None] | None = None,
    skills: Skills | None = None,
) -> Turn:
    """Answer `text` with a skill if one recognizes it, otherwise with the model.

    The reply is printed as it streams and, if speech is on, spoken as it arrives.

    `wait` replaces the plain wait for speech to finish; it may stop the speaker
    and return why (hands-free mode uses it to notice being interrupted by voice).
    The returned Turn's `reason` is that, "stopped" after Ctrl-C, or None.

    Timings are measured from `started`: when you pressed Enter to send, when you
    pressed Enter to stop recording, or when the end of your speech was detected.
    """
    print("fikiti › ", end="", flush=True)
    started = started or time.perf_counter()
    first_token = text_done = None
    turn = Turn(transcribe_ms=stt_seconds * 1000 if stt_seconds is not None else None)
    chunker = SentenceChunker()
    parts: list[str] = []
    if speaker:
        speaker.start_turn()

    handled = skills.handle(text) if skills else None
    turn.skill, skill_reply = handled if handled else (None, None)
    stream = _canned(skill_reply.text) if skill_reply else session.stream_reply(text)
    try:
        for chunk in stream:
            first_token = first_token or time.perf_counter()
            parts.append(chunk)
            print(chunk, end="", flush=True)
            if speaker:
                for sentence in chunker.feed(chunk):
                    speaker.say(sentence)
        text_done = time.perf_counter()
        print()
        if speaker:
            if rest := chunker.flush():
                speaker.say(rest)
            if wait:
                turn.reason = wait(speaker)
            else:
                speaker.wait()
            if turn.reason:
                print(f"[{reason_label(turn.reason)}]")
    except KeyboardInterrupt:
        if speaker:
            speaker.stop()
        print(" [stopped]" if text_done is None else "[stopped]")
        turn.reason = "stopped"
    except LLMError as e:
        turn.error = type(e).__name__
        log.warning("model request failed: %s", e)
        print()
        print(f"error: {e}", file=sys.stderr)
        turn.reply_text = _SPOKEN_ERRORS.get(turn.error, "Sorry, something went wrong.")
        if speaker:
            speaker.stop()
            speaker.say(turn.reply_text)
            try:
                speaker.wait()
            except KeyboardInterrupt:
                speaker.stop()
    finally:
        stream.close()
        if skill_reply:
            session.add_exchange(text, skill_reply.text)
            if skill_reply.then:
                try:
                    skill_reply.then()
                except Exception as e:
                    log.warning("%s skill's follow-up action failed: %s", turn.skill, e)
                    print(f"error: {e}", file=sys.stderr)

    turn.reply_chars = len("".join(parts))
    turn.reply_text = turn.reply_text or "".join(parts).strip()
    if first_token and not turn.skill:
        turn.first_token_ms = (first_token - started) * 1000
    if text_done and not turn.skill:
        turn.text_done_ms = (text_done - started) * 1000
    if speaker and speaker.first_sound_at:
        turn.first_audio_ms = (speaker.first_sound_at - started) * 1000
    turn.total_ms = (time.perf_counter() - started) * 1000

    if verbose:
        timings = [f"{turn.skill} skill"] if turn.skill else []
        for label, value in (("transcribe", turn.transcribe_ms), ("first token", turn.first_token_ms),
                             ("text done", turn.text_done_ms), ("first audio", turn.first_audio_ms),
                             ("total", turn.total_ms)):
            if value is not None:
                timings.append(f"{label} {value:.0f} ms")
        print(f"  ({', '.join(timings)})")
    return turn


def _canned(text: str):
    yield text


def reason_label(reason: str) -> str:
    return {"wake": "interrupted by the wake word", "speech": "interrupted"}.get(reason, reason)


class StatusLine:
    """A one-line status (listening…, hearing you…) that is overwritten in place.

    Only drawn on a real terminal; when output is piped there's nothing to overwrite.
    """

    def __init__(self) -> None:
        self.tty = sys.stdout.isatty()
        self.text: str | None = None

    def show(self, text: str) -> None:
        if text != self.text and self.tty:
            print(f"\r\033[K  {text}", end="", flush=True)
        self.text = text

    def clear(self) -> None:
        if self.text is not None and self.tty:
            print("\r\033[K", end="", flush=True)
        self.text = None


class Announcer:
    """Speaks timer and reminder alerts, which arrive from a background thread.

    `active` is True while an alert is being spoken, so hands-free mode can
    ignore the mic and not answer Fikiti's own "Time's up!".
    """

    def __init__(
        self, speaker: Speaker | None, redraw_prompt: bool = False, on_alert: Callable[[str], None] | None = None
    ) -> None:
        self.speaker = speaker
        self.redraw_prompt = redraw_prompt  # chat mode: put "you › " and any half-typed text back
        self.on_alert = on_alert  # e.g. the web page, which shows alerts in the conversation
        self._speaking = threading.Event()

    def __call__(self, message: str) -> None:
        if self.on_alert:
            self.on_alert(message)
        clear = "\r\033[K" if sys.stdout.isatty() else "\n"
        print(f"{clear}[timer] {message}", flush=True)
        if self.speaker is None:
            print("\a", end="", flush=True)  # terminal bell
        else:
            from .audio import chime

            self.speaker.play_sound(chime(self.speaker.sample_rate))
            self.speaker.say(message)
            self._speaking.set()
        if self.redraw_prompt:
            try:
                import readline

                readline.redisplay()
            except (ImportError, AttributeError):
                pass

    @property
    def active(self) -> bool:
        if self._speaking.is_set() and not (self.speaker and self.speaker.busy):
            self._speaking.clear()
        return self._speaking.is_set()


def ms(seconds: float) -> str:
    return f"{seconds * 1000:.0f} ms"

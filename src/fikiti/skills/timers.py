"""Timers and reminders."""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

MAX_SECONDS = 24 * 3600

_UNIT_SECONDS = {"h": 3600, "m": 60, "s": 1}
_DURATION = re.compile(r"(\d+(?:\.\d+)?|an?)\s*(hours?|hrs?|minutes?|mins?|seconds?|secs?)\b(\s+and a half)?")
# A whole duration phrase, with its "in"/"for" in front, for cutting it out of a reminder.
_DURATION_PHRASE = re.compile(
    r"\b(?:in|after|for)?\s*(?:(?:\d+(?:\.\d+)?|an?)\s*(?:hours?|hrs?|minutes?|mins?|seconds?|secs?)"
    r"(?:\s+and a half)?(?:\s+and\b)?\s*)+"
)
_ABOUT_TIMERS = re.compile(r"\b(?:timers?|countdown|reminders?|alarms?)\b")
_CANCEL = re.compile(r"\b(?:cancel|stop|delete|clear|remove|turn off|end|kill)\b")
_STATUS = re.compile(r"\b(?:how (?:much|long)|left|remaining|status|what timers|any timers|do i have)\b")
_SET = re.compile(r"\b(?:set|start|make|create|add)\b")
_YOURS = {"my": "your", "me": "you", "i": "you", "myself": "yourself", "i'm": "you're", "mine": "yours"}


@dataclass
class Timer:
    seconds: float
    reminder: str | None  # None for a timer; "" for a reminder that didn't say what about
    ends_at: float
    thread: threading.Timer | None = field(default=None, repr=False)

    def message(self) -> str:
        if self.reminder:
            return f"Reminder: {self.reminder}."
        if self.reminder == "":
            return "Here's the reminder you asked for."
        return f"Time's up! Your timer for {describe(self.seconds)} is done."


class Timers:
    """Countdown timers. `on_done(message)` is called from a background thread when one finishes."""

    def __init__(self, on_done: Callable[[str], None], clock: Callable[[], float] = time.monotonic) -> None:
        self.on_done = on_done
        self.clock = clock
        self._timers: list[Timer] = []
        self._lock = threading.Lock()

    def start(self, seconds: float, reminder: str | None = None) -> Timer:
        timer = Timer(seconds, reminder, ends_at=self.clock() + seconds)
        timer.thread = threading.Timer(seconds, self._finish, args=(timer,))
        timer.thread.daemon = True  # don't keep Fikiti running after you quit
        with self._lock:
            self._timers.append(timer)
        timer.thread.start()
        return timer

    def active(self) -> list[Timer]:
        with self._lock:
            return sorted(self._timers, key=lambda t: t.ends_at)

    def remaining(self, timer: Timer) -> float:
        return max(0.0, timer.ends_at - self.clock())

    def cancel_all(self) -> int:
        with self._lock:
            timers, self._timers = self._timers, []
        for timer in timers:
            timer.thread.cancel()
        return len(timers)

    def _finish(self, timer: Timer) -> None:
        with self._lock:
            if timer not in self._timers:
                return  # cancelled just as it went off
            self._timers.remove(timer)
        self.on_done(timer.message())


class TimerSkill:
    name = "timer"

    def __init__(self, timers: Timers) -> None:
        self.timers = timers
        self._awaiting_duration = False  # asked "how long?" last turn

    def handle(self, command: str) -> str | None:
        awaiting, self._awaiting_duration = self._awaiting_duration, False
        about_timers = _ABOUT_TIMERS.search(command)

        if about_timers and _CANCEL.search(command):
            return self._cancel()
        if about_timers and _STATUS.search(command):
            return self._status()
        if re.search(r"\bremind me\b", command):
            return self._remind(command)
        if about_timers or (awaiting and _only_a_duration(command)):
            seconds = parse_duration(command)
            if seconds:
                return self._start(seconds)
            if _SET.search(command) or command in ("timer", "a timer"):
                self._awaiting_duration = True
                return "How long should the timer be?"
        return None

    def _start(self, seconds: float, reminder: str | None = None) -> str:
        if seconds > MAX_SECONDS:
            return "I can only set timers for up to 24 hours."
        self.timers.start(seconds, reminder)
        if reminder is not None:
            return f"Okay, I'll remind you in {describe(seconds)}" + (f" to {reminder}." if reminder else ".")
        return f"Timer set for {describe(seconds)}."

    def _remind(self, command: str) -> str:
        seconds = parse_duration(command)
        if not seconds:
            return "When should I remind you? Say something like: remind me in 10 minutes to check the oven."
        what = _DURATION_PHRASE.sub(" ", command.split("remind me", 1)[1])
        what = re.sub(r"^\s*(?:to|that|about)\s+", "", " ".join(what.split()))
        what = " ".join(_YOURS.get(w, w) for w in what.split())
        return self._start(seconds, what)

    def _cancel(self) -> str:
        n = self.timers.cancel_all()
        if n == 0:
            return "You don't have any timers running."
        return "Cancelled your timer." if n == 1 else f"Cancelled all {n} timers."

    def _status(self) -> str:
        timers = self.timers.active()
        if not timers:
            return "You don't have any timers running."
        parts = []
        for t in timers:
            left = describe(self.timers.remaining(t))
            if t.reminder is None:
                parts.append(f"{left} left on your timer for {describe(t.seconds)}")
            else:
                parts.append(f"{left} left until your reminder" + (f" to {t.reminder}" if t.reminder else ""))
        return _join(parts)[0].upper() + _join(parts)[1:] + "."


def parse_duration(command: str) -> float | None:
    """Seconds in phrases like "5 minutes", "an hour and a half", "1 hour and 30 minutes"."""
    t = re.sub(r"\bhalf an? hour\b", "30 minutes", command)
    t = re.sub(r"\bhalf a minute\b", "30 seconds", t)
    total = 0.0
    for m in _DURATION.finditer(t):
        n = 1.0 if m.group(1) in ("a", "an") else float(m.group(1))
        if m.group(3):
            n += 0.5
        total += n * _UNIT_SECONDS[m.group(2)[0]]
    return total or None


def describe(seconds: float) -> str:
    """90 → "1 minute and 30 seconds"."""
    s = max(1, round(seconds))
    hours, rest = divmod(s, 3600)
    minutes, secs = divmod(rest, 60)
    parts = [f"{n} {unit}{'' if n == 1 else 's'}" for n, unit in ((hours, "hour"), (minutes, "minute"), (secs, "second")) if n]
    return _join(parts)


def _join(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def _only_a_duration(command: str) -> bool:
    """ "5 minutes" or "for 10 seconds" on its own: the answer to "how long should the timer be?" """
    return bool(parse_duration(command)) and not _DURATION_PHRASE.sub("", command).strip()

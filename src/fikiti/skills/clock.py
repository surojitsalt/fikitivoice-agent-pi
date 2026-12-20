"""The time and today's date."""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime

_TIME = re.compile(
    r"\bwhat time is it\b|\bwhat time it is\b|\bwhat(?:'s| is) the (?:current |exact )?time\b|\bwhats the time\b"
    r"|\btell me the time\b|^(?:the )?(?:current )?time(?: now)?$"
)
_DATE = re.compile(
    r"\bwhat(?:'s| is) (?:the |today's )?date\b|\bwhats the date\b|\bwhat day is (?:it|today)\b"
    r"|\bwhich day is it\b|\bwhat(?:'s| is) today$|^(?:the |today's )?date(?: today)?$"
)
_ELSEWHERE = re.compile(r"\b(?:in|at) (?!the moment\b|this moment\b)[a-z]")  # "what time is it in Tokyo"


class ClockSkill:
    name = "clock"

    def __init__(self, now: Callable[[], datetime] = datetime.now) -> None:
        self.now = now

    def handle(self, command: str) -> str | None:
        if re.search(r"\b(?:timers?|remind|alarm)\b", command):
            return None
        if match := _TIME.search(command):
            time = f"{self.now():%-I:%M %p}"
            if _ELSEWHERE.search(command[match.end() :]):
                return f"I only know the time here: it's {time}."
            return f"It's {time}."
        if _DATE.search(command):
            day = self.now()
            return f"Today is {day:%A}, {day:%B} {ordinal(day.day)}, {day.year}."
        return None


def ordinal(n: int) -> str:
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"

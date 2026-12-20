"""Skills: requests answered by fixed code instead of the model.

The 1B model can't be trusted with anything that has to be right: it makes up
the time, gets arithmetic wrong, and happily claims to open apps or set timers
it can't. So those requests are recognized with patterns and handled here, and
everything else goes to the model.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from .numbers import words_to_numbers


@dataclass
class SkillReply:
    text: str
    then: Callable[[], None] | None = None  # runs after the reply is spoken (muting, for example)


class Skill(Protocol):
    name: str

    def handle(self, command: str) -> str | SkillReply | None:
        """Reply to `command` (already normalized), or None if it isn't for this skill."""


_POLITE_START = re.compile(
    r"^(?:(?:hey|hi|ok|okay|so|um|uh|oh|please|fikiti|can you|could you|would you|will you|"
    r"i want you to|i'd like you to|i need you to|go ahead and|just)\s+)+"
)
_POLITE_END = re.compile(r"(?:\s+(?:please|for me|thanks|thank you|right now))+$")


def normalize(text: str) -> str:
    """Lowercase, plain punctuation, numbers as digits, and no "could you" / "please"."""
    t = text.lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)  # 1,000 → 1000
    t = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", t)  # twenty-five → twenty five
    t = re.sub(r"[^\w\s'.%+\-*/^()×÷√]", " ", t)  # drop ? ! , and the like; keep maths symbols
    t = re.sub(r"\.(?!\d)", " ", t)  # full stops, but not decimal points
    t = words_to_numbers(" ".join(t.split()))
    t = _POLITE_START.sub("", t)
    return _POLITE_END.sub("", t).strip()


class Skills:
    """Tries each skill in order; the first one that recognizes the request answers it."""

    def __init__(self, skills: list[Skill]) -> None:
        self.skills = list(skills)

    def handle(self, text: str) -> tuple[str, SkillReply] | None:
        command = normalize(text)
        if not command:
            return None
        for skill in self.skills:
            try:
                result = skill.handle(command)
            except Exception as e:
                return skill.name, SkillReply(f"Sorry, that didn't work: {e}")
            if result:
                return skill.name, result if isinstance(result, SkillReply) else SkillReply(result)
        return None


def default_skills(timers) -> Skills:
    from .apps import AppSkill
    from .clock import ClockSkill
    from .info import HelpSkill, OfflineSkill
    from .maths import MathSkill
    from .timers import TimerSkill
    from .volume import VolumeSkill

    # Order matters: "start a timer" is a timer, not an app; "open Weather" opens
    # the Weather app rather than being told there's no internet.
    return Skills([HelpSkill(), TimerSkill(timers), ClockSkill(), MathSkill(), VolumeSkill(), AppSkill(), OfflineSkill()])

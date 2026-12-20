"""What Fikiti can do, and honest answers for what it can't (anything needing the internet)."""

from __future__ import annotations

import re

HELP = (
    "I can chat and answer questions from what I know, tell you the time and date, set timers and "
    "reminders, do maths, change the volume, and open apps on this Raspberry Pi. I can't look things up online."
)
_HELP = re.compile(
    r"^(?:help|what can you do|what else can you do|what can you help (?:me )?with|what are you able to do"
    r"|what are your (?:skills|abilities|features)|what do you do|how can you help(?: me)?|what are you capable of)$"
)

# Requests that need live information. The model would answer them anyway, by making things up.
_OFFLINE = [
    (r"\b(?:weather|forecast)\b|\bis it (?:going to )?(?:rain|snow)\b|\btemperature (?:outside|today|tomorrow)\b",
     "check the weather"),
    (r"\b(?:the news|today's news|latest news|news today|headlines)\b", "get the news"),
    (r"\b(?:near me|nearby|around here|open now)\b|\b(?:closest|nearest) \w+(?: \w+)? to me\b",
     "search for places near you"),
    (r"\b(?:stock|share) price\b|\bprice of (?:bitcoin|ethereum|gold|oil)\b|\bexchange rate (?:for|between|of|from)\b",
     "check live prices"),
    (r"\bwhat's the score\b|\bwho won (?:the|last night's|today's) (?:game|match)\b", "check sports scores"),
    (r"\bsearch (?:the web|online|the internet|for)\b|\bgoogle (?:it|that|this|for)\b|\blook (?:it|that|this) up\b"
     r"|\bon the internet\b", "search the web"),
    (r"\bhow(?:'s| is) the traffic\b|\btraffic (?:today|right now|now)\b|\bdirections to\b", "check traffic or directions"),
]


class HelpSkill:
    name = "help"

    def handle(self, command: str) -> str | None:
        return HELP if _HELP.match(command) else None


class OfflineSkill:
    name = "offline"

    def handle(self, command: str) -> str | None:
        for pattern, what in _OFFLINE:
            if re.search(pattern, command):
                return f"Sorry, I can't {what}: I don't have internet access, so I'd only be guessing."
        return None

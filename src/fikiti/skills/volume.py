"""The Mac's output volume, through AppleScript."""

from __future__ import annotations

import re
import subprocess

from . import SkillReply

STEP = 10
_UP = re.compile(
    r"\b(?:volume up|turn (?:it|the volume|the sound|the music) up|turn up the (?:volume|sound|music)|louder"
    r"|(?:increase|raise) the volume|crank it up)\b"
)
_DOWN = re.compile(
    r"\b(?:volume down|turn (?:it|the volume|the sound|the music) down|turn down the (?:volume|sound|music)"
    r"|quieter|softer|(?:decrease|lower|reduce) the volume)\b"
)
_SET = re.compile(r"\b(?:set |change |put |turn )?(?:the )?volume (?:to |at )?(\d{1,3})(?: ?percent| ?%)?$")
_QUERY = re.compile(r"\bwhat(?:'s| is) the volume\b|\bhow loud is it\b|\bvolume level\b")
_MUTE = re.compile(r"(?:mute|silence)(?: (?:the )?(?:sound|audio|volume|speakers?|it|everything))?")
_UNMUTE = re.compile(r"unmute(?: .*)?")


class VolumeSkill:
    name = "volume"

    def __init__(self, run=subprocess.run) -> None:
        self.run = run

    def handle(self, command: str) -> str | SkillReply | None:
        if _MUTE.fullmatch(command):
            # Muting first would silence the confirmation, so do it once that's been said.
            return SkillReply("Muting.", then=lambda: self._osascript("set volume with output muted"))
        if _UNMUTE.fullmatch(command):
            self._osascript("set volume without output muted")
            return "Unmuted."
        if m := _SET.search(command):
            level = self._set(int(m.group(1)))
            return f"Volume set to {level} percent."
        if _UP.search(command):
            current = self._get()
            if current >= 100:
                return "The volume is already at maximum."
            return f"Volume up to {self._set(current + STEP)} percent."
        if _DOWN.search(command):
            current = self._get()
            if current <= 0:
                return "The volume is already all the way down."
            return f"Volume down to {self._set(current - STEP)} percent."
        if _QUERY.search(command):
            return f"The volume is at {self._get()} percent."
        return None

    def _get(self) -> int:
        out = self._osascript("output volume of (get volume settings)")
        try:
            return int(out)
        except ValueError:
            raise RuntimeError("this output device doesn't report a volume") from None

    def _set(self, level: int) -> int:
        level = max(0, min(100, level))
        self._osascript(f"set volume output volume {level} without output muted")
        return level

    def _osascript(self, script: str) -> str:
        result = self.run(["osascript", "-e", script], capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or "osascript failed")
        return result.stdout.strip()

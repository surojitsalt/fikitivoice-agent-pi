"""The Pi's output volume: through PipeWire (wpctl) if it's running, else ALSA (amixer)."""

from __future__ import annotations

import re
import shutil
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

    def __init__(self, run=subprocess.run, which=shutil.which) -> None:
        self.run = run
        self.which = which
        self._mixer = None  # found on first use

    def handle(self, command: str) -> str | SkillReply | None:
        if _MUTE.fullmatch(command):
            # Muting first would silence the confirmation, so do it once that's been said.
            return SkillReply("Muting.", then=lambda: self.mixer.mute(True))
        if _UNMUTE.fullmatch(command):
            self.mixer.mute(False)
            return "Unmuted."
        if m := _SET.search(command):
            return f"Volume set to {self._set(int(m.group(1)))} percent."
        if _UP.search(command):
            current = self.mixer.get()
            if current >= 100:
                return "The volume is already at maximum."
            return f"Volume up to {self._set(current + STEP)} percent."
        if _DOWN.search(command):
            current = self.mixer.get()
            if current <= 0:
                return "The volume is already all the way down."
            return f"Volume down to {self._set(current - STEP)} percent."
        if _QUERY.search(command):
            return f"The volume is at {self.mixer.get()} percent."
        return None

    def _set(self, level: int) -> int:
        level = max(0, min(100, level))
        self.mixer.set(level)
        self.mixer.mute(False)
        return level

    @property
    def mixer(self) -> PipeWire | Alsa:
        if self._mixer is None:
            self._mixer = self._find_mixer()
        return self._mixer

    def _find_mixer(self) -> PipeWire | Alsa:
        if self.which("wpctl"):
            pipewire = PipeWire(self._command)
            try:
                pipewire.get()  # wpctl can be installed without PipeWire running
                return pipewire
            except RuntimeError:
                pass
        if self.which("amixer"):
            return Alsa(self._command)
        raise RuntimeError("I can't find a volume control on this Pi")

    def _command(self, *args: str) -> str:
        result = self.run(list(args), capture_output=True, text=True, timeout=5)
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or f"{args[0]} failed")
        return result.stdout


class PipeWire:
    """Raspberry Pi OS with desktop."""

    SINK = "@DEFAULT_AUDIO_SINK@"

    def __init__(self, command) -> None:
        self.command = command

    def get(self) -> int:
        m = re.search(r"Volume:\s*([\d.]+)", self.command("wpctl", "get-volume", self.SINK))
        if not m:
            raise RuntimeError("this output device doesn't report a volume")
        return round(float(m[1]) * 100)

    def set(self, level: int) -> None:
        self.command("wpctl", "set-volume", self.SINK, f"{level}%")

    def mute(self, on: bool) -> None:
        self.command("wpctl", "set-mute", self.SINK, "1" if on else "0")


class Alsa:
    """Raspberry Pi OS Lite."""

    PREFERRED = ("Master", "PCM", "Speaker", "Headphone", "Digital", "HDMI")

    def __init__(self, command) -> None:
        self.command = command
        controls = re.findall(r"Simple mixer control '([^']+)'", command("amixer", "scontrols"))
        self.control = next((c for c in self.PREFERRED if c in controls), None)
        if self.control is None:
            raise RuntimeError("this output device has no volume control")

    def get(self) -> int:
        m = re.search(r"\[(\d+)%\]", self.command("amixer", "-M", "sget", self.control))
        if not m:
            raise RuntimeError("this output device doesn't report a volume")
        return int(m[1])

    def set(self, level: int) -> None:
        self.command("amixer", "-M", "sset", self.control, f"{level}%")

    def mute(self, on: bool) -> None:
        try:
            self.command("amixer", "-M", "sset", self.control, "mute" if on else "unmute")
        except RuntimeError:  # some controls have no mute switch
            if on:
                self.set(0)

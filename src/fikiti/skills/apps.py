"""Opening desktop apps, found through their .desktop files (Raspberry Pi OS with desktop)."""

from __future__ import annotations

import configparser
import difflib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

APP_DIRS = (
    Path("/usr/share/applications"),
    Path("/usr/local/share/applications"),
    Path("/var/lib/flatpak/exports/share/applications"),
    Path.home() / ".local/share/applications",
)
# What people say → names the app may have, best first.
ALIASES = {
    "browser": ("chromium", "chromium web browser", "firefox"),
    "web browser": ("chromium", "chromium web browser", "firefox"),
    "internet": ("chromium", "chromium web browser", "firefox"),
    "terminal": ("lxterminal", "terminal"),
    "files": ("file manager pcmanfm", "file manager", "files"),
    "file manager": ("file manager pcmanfm", "file manager", "files"),
    "settings": ("control centre", "raspberry pi configuration"),
    "text editor": ("mousepad", "text editor", "geany"),
    "vs code": ("visual studio code",), "vscode": ("visual studio code",), "code editor": ("visual studio code", "geany"),
    "python": ("thonny",), "video player": ("vlc media player",),
}
_OPEN = re.compile(
    r"^(?P<verb>open|launch|start|run|fire up|bring up)\s+(?:up\s+)?(?:the\s+|my\s+)?(?P<name>.+?)(?:\s+app(?:lication)?)?$"
)


@dataclass(frozen=True)
class App:
    name: str  # as shown in the menu
    file: Path


def has_display(env=os.environ) -> bool:
    return bool(env.get("WAYLAND_DISPLAY") or env.get("DISPLAY"))


class AppSkill:
    name = "apps"

    def __init__(self, app_dirs=APP_DIRS, popen=subprocess.Popen, which=shutil.which, display=has_display) -> None:
        self.app_dirs = app_dirs
        self.popen = popen
        self.which = which
        self.display = display
        self._index: dict[str, App] | None = None

    def handle(self, command: str) -> str | None:
        m = _OPEN.match(command)
        if not m:
            return None
        name = m["name"]
        app = self.find(name)
        if app is None:
            # "open Spotify" when it isn't installed deserves an answer; "run a mile" isn't about apps.
            if m["verb"] in ("open", "launch") and len(name.split()) <= 3:
                return f"I couldn't find an app called {name}."
            return None
        if not self.display():
            return f"I can't open {app.name}: this Pi isn't running a desktop."
        launcher = self.which("gtk-launch")
        if launcher is None:
            return f"Sorry, I couldn't open {app.name}."
        self.popen([launcher, app.file.name], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, start_new_session=True)  # it stays open after Fikiti exits
        return f"Opening {app.name}."

    def find(self, name: str) -> App | None:
        index = self.apps()
        for key in (*ALIASES.get(name, ()), name):
            if key in index:
                return index[key]
        close = difflib.get_close_matches(name, list(index), n=1, cutoff=0.8)  # "chromum" → Chromium
        return index[close[0]] if close else None

    def apps(self) -> dict[str, App]:
        """Installed apps by lowercase name."""
        if self._index is None:
            index: dict[str, App] = {}
            for folder in self.app_dirs:
                for file in sorted(folder.glob("*.desktop")) if folder.is_dir() else []:
                    if app := _read(file):
                        index.setdefault(app.name.lower(), app)
            self._index = index
        return self._index


def _read(file: Path) -> App | None:
    """The app a .desktop file describes, unless it's hidden from the menu or unreadable."""
    parser = configparser.ConfigParser(interpolation=None, strict=False)
    parser.optionxform = str
    try:
        parser.read(file, encoding="utf-8")
        entry = parser["Desktop Entry"]
    except (OSError, KeyError, UnicodeDecodeError, configparser.Error):
        return None
    hidden = any(entry.get(key, "").lower() == "true" for key in ("NoDisplay", "Hidden"))
    if hidden or entry.get("Type", "Application") != "Application" or not entry.get("Name"):
        return None
    return App(entry["Name"], file)

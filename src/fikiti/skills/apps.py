"""Opening apps on this Mac."""

from __future__ import annotations

import difflib
import re
import subprocess
from pathlib import Path

APP_DIRS = (
    Path("/Applications"),
    Path("/Applications/Utilities"),
    Path("/System/Applications"),
    Path("/System/Applications/Utilities"),
    Path.home() / "Applications",
)
# What people say → the app's real name.
ALIASES = {
    "settings": "system settings", "system preferences": "system settings", "preferences": "system settings",
    "vs code": "visual studio code", "vscode": "visual studio code", "code editor": "visual studio code",
    "browser": "safari", "web browser": "safari", "app store": "app store", "itunes": "music",
    "calculator app": "calculator", "facetime": "facetime", "terminal app": "terminal",
}
_VENDORS = ("google ", "microsoft ", "adobe ", "apple ")
_OPEN = re.compile(
    r"^(?P<verb>open|launch|start|run|fire up|bring up)\s+(?:up\s+)?(?:the\s+|my\s+)?(?P<name>.+?)(?:\s+app(?:lication)?)?$"
)


class AppSkill:
    name = "apps"

    def __init__(self, app_dirs=APP_DIRS, run=subprocess.run) -> None:
        self.app_dirs = app_dirs
        self.run = run
        self._index: dict[str, Path] | None = None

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
        result = self.run(["open", str(app)], capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            return f"Sorry, I couldn't open {app.stem}."
        return f"Opening {app.stem}."

    def find(self, name: str) -> Path | None:
        index = self.apps()
        key = ALIASES.get(name, name)
        if key in index:
            return index[key]
        close = difflib.get_close_matches(key, list(index), n=1, cutoff=0.8)  # "safary" → Safari
        return index[close[0]] if close else None

    def apps(self) -> dict[str, Path]:
        """Installed apps by lowercase name (and without the vendor: "chrome" for Google Chrome)."""
        if self._index is None:
            index: dict[str, Path] = {}
            for folder in self.app_dirs:
                try:
                    found = sorted([*folder.glob("*.app"), *folder.glob("*/*.app")])
                except OSError:
                    continue
                for app in found:
                    name = app.stem.lower()
                    index.setdefault(name, app)
                    for vendor in _VENDORS:
                        if name.startswith(vendor):
                            index.setdefault(name[len(vendor):], app)
            self._index = index
        return self._index

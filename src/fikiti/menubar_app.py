"""The menu-bar icon and its menu, drawn with rumps. menubar.Engine does the actual work.

Menu callbacks run on the main thread, so anything slow (switching modes, which
waits for the listening thread to stop) is handed to a background thread to
keep the menu responsive. A timer on the main thread redraws from the engine.
"""

from __future__ import annotations

import atexit
import logging
import subprocess
import threading

import rumps

from .config import Config
from .menubar import Engine

ICONS = {
    "starting": "⏳", "switching": "⏳", "sleeping": "💤", "listening": "👂", "hearing": "🎙️",
    "thinking": "💭", "speaking": "🗣️", "paused": "⏸️", "error": "⚠️",
}
MODE_LABELS = {"wake": "Wake word", "always": "Always listening", "paused": "Paused (microphone off)"}


def shorten(text: str, limit: int = 60) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


class FikitiMenu(rumps.App):
    def __init__(self, engine: Engine) -> None:
        super().__init__("Fikiti", title=ICONS["starting"], quit_button=None)
        self.engine = engine
        self.state_item = rumps.MenuItem("Starting…")  # no callback: shown greyed out, as information
        self.you_item = rumps.MenuItem("")
        self.reply_item = rumps.MenuItem("")
        self.mode_items = {mode: rumps.MenuItem(label, callback=self._mode_setter(mode))
                           for mode, label in MODE_LABELS.items()}
        self.speak_item = rumps.MenuItem("Speak replies", callback=self.toggle_speak)
        self.stop_item = rumps.MenuItem("Stop talking", callback=self.stop_talking)
        self.menu = [
            self.state_item, self.you_item, self.reply_item, None,
            *self.mode_items.values(), None,
            self.speak_item, self.stop_item, rumps.MenuItem("New conversation", callback=self.new_conversation), None,
            rumps.MenuItem("Open log folder", callback=self.open_logs),
            rumps.MenuItem("Quit Fikiti", callback=self.quit),
        ]
        for item in (self.you_item, self.reply_item):
            item._menuitem.setHidden_(True)  # until there's been a conversation
        self._drawn: dict = {}
        self.timer = rumps.Timer(self.refresh, 0.25)
        self.timer.start()

    # ------------------------------------------------------------ drawing

    def refresh(self, _timer=None) -> None:
        engine = self.engine
        state = engine.state
        self._set("title", ICONS.get(state, "❓"), lambda v: setattr(self, "title", v))
        self._set("state", engine.describe(), lambda v: setattr(self.state_item, "title", v))
        for mode, item in self.mode_items.items():
            item.state = int(engine.mode == mode)
        self.speak_item.state = int(engine.speak)
        if exchange := engine.last_exchange:
            self._set("exchange", exchange, self._show_exchange)
        engine.log_state_change()

    def _set(self, key, value, apply) -> None:
        if self._drawn.get(key) != value:  # only touch AppKit when something changed
            self._drawn[key] = value
            apply(value)

    def _show_exchange(self, exchange) -> None:
        said, answer = exchange
        self.you_item.title = f"You: {shorten(said)}"
        self.reply_item.title = f"Fikiti: {shorten(answer)}"
        for item in (self.you_item, self.reply_item):
            item._menuitem.setHidden_(False)

    # ------------------------------------------------------------ menu actions

    def _mode_setter(self, mode: str):
        return lambda _sender: _in_background(self.engine.set_mode, mode)

    def toggle_speak(self, _sender) -> None:
        _in_background(self.engine.set_speak, not self.engine.speak)

    def stop_talking(self, _sender) -> None:
        self.engine.stop_talking()

    def new_conversation(self, _sender) -> None:
        self.engine.new_conversation()
        self._drawn.pop("exchange", None)
        for item in (self.you_item, self.reply_item):
            item._menuitem.setHidden_(True)

    def open_logs(self, _sender) -> None:
        folder = self.engine.cfg.log.dir
        folder.mkdir(parents=True, exist_ok=True)
        subprocess.run(["open", str(folder)], check=False)

    def quit(self, _sender) -> None:
        self.title = "⏳"
        rumps.quit_application()  # cleanup happens in the before_quit hook set up in run()


def _in_background(fn, *args) -> None:
    threading.Thread(target=fn, args=args, name="fikiti-menu-action", daemon=True).start()


def run(cfg: Config, mode: str = "wake") -> int:
    from AppKit import NSApplication, NSApplicationActivationPolicyAccessory

    NSApplication.sharedApplication().setActivationPolicy_(NSApplicationActivationPolicyAccessory)  # no Dock icon
    engine = Engine(cfg, mode)

    @rumps.events.before_quit.register
    def _on_quit() -> None:
        # Quitting (the menu, or Ctrl-C in the terminal) ends the process through AppKit's
        # exit(), which skips Python's own shutdown: close things down here instead.
        engine.shutdown()
        logging.shutdown()
        atexit._run_exitfuncs()

    threading.Thread(target=engine.start, name="fikiti-load", daemon=True).start()
    try:
        FikitiMenu(engine).run()
    finally:
        engine.shutdown()
    return 0

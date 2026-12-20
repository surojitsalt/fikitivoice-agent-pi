"""Logs: errors and warnings in fikiti.log, and per-turn timings in turns.jsonl.

The timing log never records what was said, only how long each stage took,
so `fikiti stats` can show where the time goes.
"""

from __future__ import annotations

import json
import logging
import statistics
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import LogConfig

log = logging.getLogger("fikiti")

STAGES = ("transcribe_ms", "first_token_ms", "first_audio_ms", "total_ms")
_LABELS = {"transcribe_ms": "transcribe", "first_token_ms": "first token", "first_audio_ms": "first audio",
           "total_ms": "total"}


def setup_logging(cfg: LogConfig) -> Path | None:
    """Send Fikiti's log messages to a rotating file (never the terminal). Returns its path."""
    try:
        cfg.dir.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(cfg.dir / "fikiti.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    except OSError:
        return None  # an unwritable log folder must not stop Fikiti
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    return cfg.dir / "fikiti.log"


class TurnLog:
    """Appends one JSON line per turn. Silently does nothing if it can't write."""

    def __init__(self, path: Path | None) -> None:
        self.path = path

    @classmethod
    def from_config(cls, cfg: LogConfig) -> TurnLog:
        return cls(cfg.dir / "turns.jsonl" if cfg.turns else None)

    def write(self, **fields) -> None:
        if self.path is None:
            return
        record = {"ts": datetime.now().isoformat(timespec="seconds"), **fields}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except OSError as e:
            log.warning("couldn't write the turn log: %s", e)


def summarize(path: Path) -> str:
    """A table of median and 90th-percentile times per stage, for each way of talking to Fikiti."""
    if not path.exists():
        return f"No turns logged yet ({path} doesn't exist)."
    turns = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            turns.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not turns:
        return f"No turns logged yet in {path}."

    lines = [f"{len(turns)} turns logged since {turns[0].get('ts', '?')[:10]}  ({path})", ""]
    lines.append(f"{'':14}{'stage':13}{'median':>9}{'p90':>9}{'turns':>7}")
    for mode in sorted({t.get("mode", "?") for t in turns}):
        group = [t for t in turns if t.get("mode") == mode]
        first = True
        for stage in STAGES:
            values = sorted(t[stage] for t in group if isinstance(t.get(stage), (int, float)))
            if not values:
                continue
            p90 = values[min(len(values) - 1, round(0.9 * (len(values) - 1)))]
            lines.append(f"{mode if first else '':14}{_LABELS[stage]:13}{statistics.median(values):>6.0f} ms"
                         f"{p90:>6.0f} ms{len(values):>7}")
            first = False

    by_skill = sum(1 for t in turns if t.get("skill"))
    interrupted = sum(1 for t in turns if t.get("reason") in ("speech", "wake", "stopped"))
    errors = sum(1 for t in turns if t.get("error"))
    lines += ["", f"Skills answered {by_skill} of {len(turns)} turns ({by_skill * 100 // len(turns)}%); "
                  f"{interrupted} interrupted or stopped; {errors} with errors."]
    lines.append("Times for spoken turns start when the end of your speech was detected or you pressed Enter.")
    return "\n".join(lines)

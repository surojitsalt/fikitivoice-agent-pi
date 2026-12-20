"""Load Fikiti's settings from config.yaml, falling back to built-in defaults."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_FILE = Path("config.yaml")
# The project folder (with config.yaml and models/) when Fikiti is run from its source
# checkout, as `uv run` does: src/fikiti/config.py → the folder two levels above src/.
# Started from any other folder, Fikiti still finds its settings and voice there.
PROJECT_DIR = Path(__file__).resolve().parents[2]
INTERRUPT_MODES = ("auto", "speech", "wake_word", "off")

DEFAULT_SYSTEM_PROMPT = """\
You are Fikiti, a friendly voice assistant running locally on the user's computer.
You have no internet access, so answer only from what you already know. You don't know
the current time or today's date.
Other parts of Fikiti handle the time and date, timers, reminders, maths, the volume and
opening apps. If asked what you can do, mention those, and that you can't look things up online.
Your replies are spoken aloud, so:
- Answer in one to three short sentences unless the user asks for more.
- Use plain, conversational language.
- Never use markdown, bullet points, headings, code blocks, emoji, or URLs.
- If you don't know something, say so briefly instead of guessing.
- If a request is unclear, ask one short clarifying question."""


@dataclass
class LLMConfig:
    model: str = "llama3.2:1b"
    host: str = "http://localhost:11434"
    temperature: float = 0.6
    num_ctx: int = 4096
    keep_alive: str = "30m"
    max_history_turns: int = 10
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    auto_start: bool = True  # start Ollama if it isn't running (only for a local host)


@dataclass
class STTConfig:
    model: str = "mlx-community/whisper-small-mlx"
    language: str | None = "en"  # None lets Whisper guess, which is unreliable on short clips
    initial_prompt: str | None = None  # e.g. names Whisper should spell correctly
    max_seconds: float = 30.0  # longest recording kept, push-to-talk or hands-free


@dataclass
class ListenConfig:
    """Hands-free mode: how speech is detected in the continuous microphone stream."""

    threshold: float = 0.5  # speech probability that starts an utterance
    end_silence_ms: int = 600  # this much quiet ends it
    min_speech_ms: int = 250  # shorter bursts (coughs, clicks) are ignored
    pre_roll_ms: int = 300  # audio kept from just before speech started, so the first word isn't clipped
    resume_delay_ms: int = 300  # wait after Fikiti stops talking, so it doesn't hear its own echo
    # How you can interrupt Fikiti while it talks. "speech": just start talking (needs
    # headphones, or it hears itself). "wake_word": say the wake word (fine on speakers).
    # "auto": speech if the output device looks like headphones, else wake_word.
    interrupt: str = "auto"

    def __post_init__(self) -> None:
        if self.interrupt not in INTERRUPT_MODES:
            raise ValueError(f"listen.interrupt must be one of {', '.join(INTERRUPT_MODES)}, not {self.interrupt!r}")


@dataclass
class WakeConfig:
    model: str = "hey_jarvis"  # built-in openWakeWord model, or a path to a custom .onnx
    threshold: float = 0.5  # 0–1; raise it if Fikiti wakes up by mistake
    listen_seconds: float = 6.0  # after the wake word alone, how long to wait for your question
    follow_up_seconds: float = 8.0  # after an answer, how long a follow-up needs no wake word
    chime: bool = True  # short sound when Fikiti wakes up


@dataclass
class TTSConfig:
    model_path: Path = Path("models/kokoro-v1.0.onnx")
    voices_path: Path = Path("models/voices-v1.0.bin")
    voice: str = "af_heart"
    speed: float = 1.0
    lang: str = "en-us"


@dataclass
class LogConfig:
    dir: Path = Path("~/Library/Logs/Fikiti")  # fikiti.log (errors, warnings) and turns.jsonl (timings)
    turns: bool = True  # record how long each stage of every turn took; no transcripts are kept


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    listen: ListenConfig = field(default_factory=ListenConfig)
    wake: WakeConfig = field(default_factory=WakeConfig)
    log: LogConfig = field(default_factory=LogConfig)


def find_config() -> Path | None:
    """./config.yaml if there is one, else the project's own config.yaml (or None)."""
    for candidate in (DEFAULT_CONFIG_FILE, PROJECT_DIR / DEFAULT_CONFIG_FILE.name):
        if candidate.is_file():
            return candidate
    return None


def load_config(path: Path | None = None) -> Config:
    """Read config from `path`, or from find_config() if none is given.

    Relative model paths are resolved against the config file's folder, so
    Fikiti finds its models no matter which directory it is started from.
    """
    if path is not None:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
    else:
        path = find_config()
        if path is None:
            base = PROJECT_DIR if (PROJECT_DIR / "models").is_dir() else Path.cwd()
            return _resolve_paths(Config(), base)

    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    _reject_unknown(Config, data, where=str(path))

    cfg = Config(
        llm=_build(LLMConfig, data.get("llm"), where=f"{path}: llm"),
        stt=_build(STTConfig, data.get("stt"), where=f"{path}: stt"),
        tts=_build(TTSConfig, data.get("tts"), where=f"{path}: tts"),
        listen=_build(ListenConfig, data.get("listen"), where=f"{path}: listen"),
        wake=_build(WakeConfig, data.get("wake"), where=f"{path}: wake"),
        log=_build(LogConfig, data.get("log"), where=f"{path}: log"),
    )
    return _resolve_paths(cfg, path.resolve().parent)


def _build(cls: type, data: Any, where: str):
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected a mapping")
    _reject_unknown(cls, data, where)
    return cls(**data)


def _reject_unknown(cls: type, data: dict, where: str) -> None:
    unknown = set(data) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"{where}: unknown setting(s): {', '.join(sorted(unknown))}")


def _resolve_paths(cfg: Config, base: Path) -> Config:
    for name in ("model_path", "voices_path"):
        p = Path(getattr(cfg.tts, name)).expanduser()
        setattr(cfg.tts, name, p if p.is_absolute() else base / p)
    log_dir = Path(cfg.log.dir).expanduser()
    cfg.log.dir = log_dir if log_dir.is_absolute() else base / log_dir
    return cfg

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

# Kept short on purpose: a Pi reads the prompt at tens of tokens per second.
# Keep this short and positive. Told that it doesn't know the time and should admit what it doesn't
# know, a model this small says "I don't know" to one simple question in four.
DEFAULT_SYSTEM_PROMPT = """\
You are Fikiti, a helpful voice assistant. Answer each question directly and correctly in one or two short, plain \
sentences, as they will be spoken aloud.
Never use markdown, lists, code, emoji or URLs.
You are offline, so you can't know today's news or anything personal about the user."""


@dataclass
class LLMConfig:
    model: str = "llama3.2:1b-instruct-q4_K_M"  # llama3.2:1b, compressed from 1.3 GB to 0.8 GB
    host: str = "http://localhost:11434"
    temperature: float = 0.6
    num_ctx: int = 2048
    keep_alive: str = "30m"
    max_history_turns: int = 6
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    auto_start: bool = True  # start Ollama if it isn't running (only for a local host)


@dataclass
class STTConfig:
    model_dir: Path = Path("models/moonshine-tiny-en")
    threads: int = 4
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
    model: str = "hey_fikiti"  # the built-in one, or a path to a custom openWakeWord-style .onnx
    threshold: float = 0.7  # 0–1; raise it if Fikiti wakes up by mistake
    listen_seconds: float = 6.0  # after the wake word alone, how long to wait for your question
    follow_up_seconds: float = 8.0  # after an answer, how long a follow-up needs no wake word
    chime: bool = True  # short sound when Fikiti wakes up


@dataclass
class TTSConfig:
    model_dir: Path = Path("models/piper-amy")  # a Piper voice folder from sherpa-onnx's tts-models release
    speaker: int = 0  # for voices with several speakers
    speed: float = 1.0
    threads: int = 4


@dataclass
class AudioConfig:
    """Which sound devices to use: a number, or part of a name, from `uv run python -m sounddevice`."""

    input_device: int | str | None = None  # None: the system's default microphone
    output_device: int | str | None = None  # None: the system's default output


@dataclass
class LogConfig:
    dir: Path = Path("~/.local/state/fikiti")  # fikiti.log (errors, warnings) and turns.jsonl (timings)
    turns: bool = True  # record how long each stage of every turn took; no transcripts are kept


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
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
        audio=_build(AudioConfig, data.get("audio"), where=f"{path}: audio"),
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
    def resolve(path) -> Path:
        p = Path(path).expanduser()
        return p if p.is_absolute() else base / p

    cfg.stt.model_dir = resolve(cfg.stt.model_dir)
    cfg.tts.model_dir = resolve(cfg.tts.model_dir)
    cfg.log.dir = resolve(cfg.log.dir)
    if cfg.wake.model.endswith(".onnx"):  # a file, not the name of the built-in model
        cfg.wake.model = str(resolve(cfg.wake.model))
    return cfg

"""Setup helpers: download the model files, and check the whole stack works."""

from __future__ import annotations

import difflib
import hashlib
import importlib
import platform
import re
import shutil
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from .config import Config
from .llm import ChatSession, LLMError
from .stt import MODEL_FILES
from .tts import voice_file

SHERPA_RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
REQUIRED_MODULES = ("ollama", "yaml", "numpy", "onnxruntime", "sounddevice", "sherpa_onnx")
ROUND_TRIP_PHRASE = "Hello there, this is a quick test of the speech system."


# ---------------------------------------------------------------- download


@dataclass(frozen=True)
class Archive:
    label: str
    url: str
    sha256: str


MOONSHINE = Archive(
    "Moonshine speech recognition",
    f"{SHERPA_RELEASES}/asr-models/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2",
    "9ec31b342d8fa3240c3b81b8f82e1cf7e3ac467c93ca5a999b741d5887164f8d",
)
PIPER_AMY = Archive(
    "Piper voice Amy",
    f"{SHERPA_RELEASES}/tts-models/vits-piper-en_US-amy-medium-int8.tar.bz2",
    "bd23c0aa629eb3719448582f45ede49e8fa6a679061fed5eab16a6a6fd8e7e82",
)


def download_models(cfg: Config) -> int:
    for archive, folder, present in (
        (MOONSHINE, cfg.stt.model_dir, _stt_present(cfg)),
        (PIPER_AMY, cfg.tts.model_dir, _tts_present(cfg)),
    ):
        if present:
            print(f"{archive.label}: already in {folder}")
        else:
            _fetch(archive, folder)
    print("Done. Run `uv run fikiti check` to verify everything works.")
    return 0


def _stt_present(cfg: Config) -> bool:
    return all((cfg.stt.model_dir / name).exists() for name in MODEL_FILES)


def _tts_present(cfg: Config) -> bool:
    return voice_file(cfg.tts.model_dir) is not None and (cfg.tts.model_dir / "espeak-ng-data").is_dir()


def _fetch(archive: Archive, folder: Path) -> None:
    """Download an archive, check it's the expected file, and unpack it as `folder`."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".download-") as tmp:  # same disk, so moving is instant
        packed, unpacked = Path(tmp) / "archive.tar.bz2", Path(tmp) / "unpacked"
        digest = hashlib.sha256()
        with httpx.stream("GET", archive.url, follow_redirects=True, timeout=60) as resp:
            resp.raise_for_status()
            total, done = int(resp.headers.get("Content-Length", 0)), 0
            with packed.open("wb") as out:
                for chunk in resp.iter_bytes(1 << 20):
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if total:
                        print(f"\r{archive.label}: {done * 100 // total}% of {total / 1e6:.0f} MB", end="", flush=True)
        print(flush=True)
        if digest.hexdigest() != archive.sha256:
            raise OSError(f"The download of {archive.label} was incomplete or has changed. Try again.")
        with tarfile.open(packed) as tar:
            tar.extractall(unpacked, filter="data")
        (top,) = unpacked.iterdir()  # these archives hold a single folder
        if folder.exists():
            shutil.rmtree(folder)  # a partial copy: _present() said something is missing
        top.rename(folder)


# ---------------------------------------------------------------- check


class _Report:
    def __init__(self) -> None:
        self.failures = 0

    def section(self, title: str) -> None:
        print(f"\n{title}")

    def item(self, ok: bool, label: str, detail: str = "") -> bool:
        print(f"  {'✓' if ok else '✗'} {label}" + (f"  ({detail})" if detail else ""))
        self.failures += not ok
        return ok


def check(cfg: Config) -> int:
    r = _Report()

    r.section("This computer")
    r.item(*_computer())

    r.section("Python packages")
    for module in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
            r.item(True, module)
        except Exception as e:
            r.item(False, module, str(e))

    r.section("Ollama")
    try:
        started = time.perf_counter()
        ChatSession(cfg.llm).ensure_ready()
        r.item(True, f"{cfg.llm.model} is loaded", f"{(time.perf_counter() - started) * 1000:.0f} ms")
    except LLMError as e:
        r.item(False, cfg.llm.model, str(e))

    r.section("Audio devices")
    try:
        import sounddevice as sd

        for kind in ("input", "output"):
            try:
                device = cfg.audio.input_device if kind == "input" else cfg.audio.output_device
                r.item(True, f"{kind}: {sd.query_devices(device, kind)['name']}")
            except Exception as e:
                r.item(False, f"no {kind} device", str(e))
    except Exception as e:
        r.item(False, "sounddevice unavailable", str(e))

    r.section("Models")
    models_ok = all([
        r.item(_stt_present(cfg), f"speech recognition in {cfg.stt.model_dir}"),
        r.item(_tts_present(cfg), f"voice in {cfg.tts.model_dir}"),
    ])

    r.section("Speech round trip (Piper speaks, Moonshine listens)")
    speech = tts = None
    if models_ok:
        try:
            heard, detail, speech, tts = _round_trip(cfg, ROUND_TRIP_PHRASE)
            score = difflib.SequenceMatcher(None, _normalise(ROUND_TRIP_PHRASE), _normalise(heard)).ratio()
            r.item(score >= 0.8, f'heard "{heard}"', detail)
        except Exception as e:
            r.item(False, "round trip failed", f"{type(e).__name__}: {e}")
    else:
        print("  - skipped: run `uv run fikiti download-models` first")

    r.section("Voice detection for hands-free mode (Silero)")
    if speech is not None:
        try:
            r.item(*_vad_check(cfg, speech))
        except Exception as e:
            r.item(False, "voice detection failed", f"{type(e).__name__}: {e}")
    else:
        print("  - skipped: needs the speech round trip")

    r.section("Wake word for --wake mode")
    if speech is not None:
        try:
            r.item(*_wake_check(cfg, tts, speech))
        except Exception as e:
            r.item(False, "wake word failed", f"{type(e).__name__}: {e}")
    else:
        print("  - skipped: needs the speech round trip")

    print("\nAll checks passed." if not r.failures else f"\n{r.failures} check(s) failed.")
    return 0 if not r.failures else 1


def _computer() -> tuple[bool, str, str]:
    """The board, its memory, and whether it runs a 64-bit system (the models need one)."""
    try:
        name = Path("/proc/device-tree/model").read_text().strip("\0\n ")
    except OSError:
        name = f"{platform.system()} {platform.machine()}"
    try:
        kilobytes = int(re.search(r"MemTotal:\s*(\d+)", Path("/proc/meminfo").read_text())[1])
        memory = f"{kilobytes / 1e6:.0f} GB of memory"
    except (OSError, TypeError):
        memory = ""
    if platform.machine() not in ("aarch64", "arm64", "x86_64"):
        return False, name, f"{platform.machine()}: Fikiti needs the 64-bit Raspberry Pi OS"
    return True, name, memory


def _round_trip(cfg: Config, phrase: str):
    """Returns (what it heard, timing detail, the speech as 16 kHz audio, the TTS)."""
    from .audio import resample
    from .stt import MoonshineSTT
    from .tts import PiperTTS

    t0 = time.perf_counter()
    tts = PiperTTS(cfg.tts)
    speech = tts.synthesize(phrase)
    t1 = time.perf_counter()
    stt = MoonshineSTT(cfg.stt)
    speech = resample(speech, tts.sample_rate, stt.sample_rate)
    heard = stt.transcribe(speech)
    t2 = time.perf_counter()

    detail = f"TTS {(t1 - t0) * 1000:.0f} ms, STT {(t2 - t1) * 1000:.0f} ms, both include model loading"
    return heard.text or f"(nothing: {heard.problem})", detail, speech, tts


def _wake_check(cfg: Config, tts, plain_speech) -> tuple[bool, str, str]:
    """The wake phrase followed by a question should wake it once; ordinary speech never."""
    import numpy as np

    from .audio import resample
    from .wake import WakeWordDetector

    detector = WakeWordDetector(cfg.wake.model, cfg.wake.threshold)

    def times_woken(audio) -> int:
        detector.reset()
        padded = np.concatenate([np.zeros(16_000, np.float32), audio, np.zeros(16_000, np.float32)])
        return sum(detector(padded[i : i + 512]) for i in range(0, len(padded) - 511, 512))

    said = f"{detector.phrase.capitalize()}, what time is it?"
    woken = times_woken(resample(tts.synthesize(said), tts.sample_rate, 16_000))
    false_wakes = times_woken(plain_speech)
    ok = woken == 1 and false_wakes == 0
    label = f"woke on “{said}”, not on ordinary speech" if ok else "unexpected result"
    return ok, label, f"woke {woken}× on the phrase, {false_wakes}× on the test sentence"


def _vad_check(cfg: Config, speech) -> tuple[bool, str, str]:
    """Silence, the test sentence, silence: the detector should find exactly one utterance."""
    import numpy as np

    from .vad import FRAME, SAMPLE_RATE, SileroVAD, UtteranceDetector

    vad, detector = SileroVAD(), UtteranceDetector(cfg.listen, cfg.stt.max_seconds)
    silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
    audio = np.concatenate([silence, speech, silence])
    found = []
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        frame = audio[i : i + FRAME]
        if (utterance := detector.feed(frame, vad(frame))) is not None:
            found.append(len(utterance) / SAMPLE_RATE)
    if len(found) == 1:
        detail = f"{found[0]:.1f} s kept for a {len(speech) / SAMPLE_RATE:.1f} s sentence, including lead-in"
        return True, "found the sentence between two seconds of silence", detail
    return False, f"expected 1 utterance, found {len(found)}", ", ".join(f"{s:.1f} s" for s in found)


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()

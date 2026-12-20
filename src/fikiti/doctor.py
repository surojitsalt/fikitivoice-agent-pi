"""Setup helpers: download the model files, and check the whole stack works."""

from __future__ import annotations

import difflib
import importlib
import re
import time
from pathlib import Path

import httpx

from .config import Config
from .llm import ChatSession, LLMError

KOKORO_RELEASE_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
REQUIRED_MODULES = ("ollama", "yaml", "numpy", "sounddevice", "mlx_whisper", "kokoro_onnx")
ROUND_TRIP_PHRASE = "Hello there, this is a quick test of the speech system."


# ---------------------------------------------------------------- download


def download_models(cfg: Config) -> int:
    from huggingface_hub import snapshot_download

    print(f"Whisper model {cfg.stt.model} (cached by Hugging Face under ~/.cache/huggingface)")
    snapshot_download(cfg.stt.model)

    for dest, filename in (
        (cfg.tts.model_path, "kokoro-v1.0.onnx"),
        (cfg.tts.voices_path, "voices-v1.0.bin"),
    ):
        if dest.exists():
            print(f"Kokoro {dest.name}: already downloaded")
            continue
        _download(f"{KOKORO_RELEASE_URL}/{filename}", dest)

    print("Done. Run `uv run fikiti check` to verify everything works.")
    return 0


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        with partial.open("wb") as out:
            for chunk in resp.iter_bytes(1 << 20):
                out.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\rKokoro {dest.name}: {done * 100 // total}% of {total / 1e6:.0f} MB", end="", flush=True)
    print()
    if total and done != total:
        raise OSError(f"Download of {dest.name} was incomplete ({done} of {total} bytes)")
    partial.replace(dest)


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
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()  # mlx-whisper's cache lookup would otherwise print a progress bar
    r = _Report()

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
                r.item(True, f"{kind}: {sd.query_devices(kind=kind)['name']}")
            except Exception as e:
                r.item(False, f"no default {kind} device", str(e))
    except Exception as e:
        r.item(False, "sounddevice unavailable", str(e))

    r.section("Models")
    whisper_ok = r.item(_whisper_cached(cfg.stt.model), f"Whisper {cfg.stt.model}")
    kokoro_ok = all(
        [r.item(p.exists(), f"Kokoro {p.name}", "" if p.exists() else f"missing: {p}")
         for p in (cfg.tts.model_path, cfg.tts.voices_path)]
    )

    r.section("Speech round trip (Kokoro speaks, Whisper listens)")
    speech = tts = None
    if whisper_ok and kokoro_ok:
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

    r.section("Wake word for --wake mode (openWakeWord)")
    if speech is not None:
        try:
            r.item(*_wake_check(cfg, tts, speech))
        except Exception as e:
            r.item(False, "wake word failed", f"{type(e).__name__}: {e}")
    else:
        print("  - skipped: needs the speech round trip")

    print("\nAll checks passed." if not r.failures else f"\n{r.failures} check(s) failed.")
    return 0 if not r.failures else 1


def _whisper_cached(repo: str) -> bool:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(repo, local_files_only=True)
        return True
    except Exception:
        return False


def _round_trip(cfg: Config, phrase: str):
    """Returns (what Whisper heard, timing detail, the speech as 16 kHz audio, the TTS)."""
    from .audio import resample
    from .stt import WhisperSTT
    from .tts import KokoroTTS

    t0 = time.perf_counter()
    tts = KokoroTTS(cfg.tts)
    speech = tts.synthesize(phrase)
    t1 = time.perf_counter()
    stt = WhisperSTT(cfg.stt)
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

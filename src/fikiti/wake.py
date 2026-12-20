"""Wake word detection: is someone saying "hey Fikiti"?

Two small models from openWakeWord turn sound into speech features, 80 ms at a
time, and a tiny one on top (trained for one phrase) scores the last 1.3 s. They
are run directly with onnxruntime, the way openWakeWord's own streaming code
does, so the openwakeword package (and scipy and scikit-learn with it) isn't needed.
"""

from __future__ import annotations

import difflib
import re
from importlib.resources import files
from pathlib import Path

import numpy as np

CHUNK = 1280  # samples per step: 80 ms at 16 kHz
BUILT_IN = ("hey_fikiti",)

_CONTEXT = 480  # samples of the previous chunk the spectrogram needs in front of each one
_MEL_FRAMES = 76  # spectrogram frames behind each feature (each chunk adds 8)
_FEATURES = 16  # features behind each score


class WakeError(RuntimeError):
    """The wake word model can't be loaded; the message is safe to show the user."""


def session(path, threads: int = 1):
    """An onnxruntime session for a tiny model: one thread, and no busy-waiting between calls."""
    import onnxruntime as rt

    options = rt.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return rt.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


class Features:
    """Speech features for the last 1.3 s of audio, updated 80 ms at a time."""

    def __init__(self) -> None:
        assets = files("fikiti") / "assets"
        self._mel = session(assets / "melspectrogram.onnx")
        self._embedding = session(assets / "embedding_model.onnx")
        self._quiet = (
            np.zeros(_CONTEXT, dtype=np.float32),
            np.ones((_MEL_FRAMES, 32), dtype=np.float32),
            np.zeros((_FEATURES, 96), dtype=np.float32),
        )
        self.reset()
        # Remember what a quiet room looks like, and go back to that on every reset. Starting from
        # blanks instead looks like nothing the wake word model knows, and can set it off.
        hush = np.random.default_rng(0).normal(0, 5, (_FEATURES + _MEL_FRAMES // 8 + 1, CHUNK))
        for chunk in np.round(hush).astype(np.float32):
            self.add(chunk)
        self._quiet = self.tail, self.mels, self.window

    def reset(self) -> None:
        self.tail, self.mels, self.window = self._quiet

    def add(self, chunk: np.ndarray) -> np.ndarray:
        """Take the next CHUNK samples (float32, in the 16-bit range); returns the last 16 features."""
        self.mels = np.concatenate([self.mels, self.spectrogram(chunk)])[-_MEL_FRAMES:]
        self.window = np.concatenate([self.window, self.embed(self.mels[None])])[-_FEATURES:]
        return self.window

    def spectrogram(self, chunk: np.ndarray) -> np.ndarray:
        samples = np.concatenate([self.tail, chunk])
        self.tail = samples[-_CONTEXT:]
        return self._mel.run(None, {"input": samples[None]})[0].reshape(-1, 32) / 10 + 2

    def embed(self, mels: np.ndarray) -> np.ndarray:
        """One feature for each block of 76 spectrogram frames."""
        return self._embedding.run(None, {"input_1": mels[..., None]})[0].reshape(-1, 96)


class WakeWordDetector:
    """Listens for one wake phrase in 16 kHz float32 frames of any size.

    `model` is "hey_fikiti", or a path to any openWakeWord-style .onnx model. The
    phrase is taken from the file name: hey_jarvis_v0.1.onnx is "hey jarvis".
    """

    def __init__(self, model: str = "hey_fikiti", threshold: float = 0.7) -> None:
        assets = files("fikiti") / "assets"
        if model in BUILT_IN:
            path = Path(str(assets / f"{model}.onnx"))
        elif Path(model).expanduser().is_file():
            path = Path(model).expanduser()
        else:
            raise WakeError(f"Unknown wake word model {model!r}. Built-in: {', '.join(BUILT_IN)}, "
                            "or give the path to a custom .onnx model.")
        self._features = Features()
        self._model = session(path)
        self._input = self._model.get_inputs()[0].name
        self.threshold = threshold
        self.phrase = re.sub(r"_v\d+(\.\d+)*$", "", path.stem).replace("_", " ")  # "hey fikiti"
        self.last_score = 0.0
        self.reset()

    def __call__(self, frame: np.ndarray) -> bool:
        """Feed audio; True if the wake phrase was just heard (the detector then resets itself)."""
        # The models were trained on 16-bit samples, so match that range and rounding.
        pcm = np.round(np.clip(np.asarray(frame, dtype=np.float32), -1.0, 1.0) * 32767)
        self._pending = np.concatenate([self._pending, pcm.astype(np.float32)])
        while len(self._pending) >= CHUNK:
            chunk, self._pending = self._pending[:CHUNK], self._pending[CHUNK:]
            self.last_score = self._score(chunk)
            if self.last_score >= self.threshold:
                self.reset()
                return True
        return False

    def reset(self) -> None:
        """Forget recent audio, so the phrase that just fired can't fire again."""
        self._pending = np.zeros(0, dtype=np.float32)
        self._features.reset()

    def _score(self, chunk: np.ndarray) -> float:
        window = self._features.add(chunk)[None]
        return float(self._model.run(None, {self._input: window})[0].reshape(-1)[0])


_HEYS = {"hey", "hay", "hi", "he", "a", "ay", "eh", "hei", "heya", "they", "say", "hate", "okay", "ok"}


def strip_wake_phrase(text: str, phrase: str, woke: bool = False) -> tuple[str, bool]:
    """Remove the wake phrase, and anything said before it, from a transcript.

    Returns (the rest, whether it was found). An exact match can be anywhere, and the
    last word of the phrase is enough ("Fikiti, what time is it?", and the other way
    round, "What time is it, Fikiti?"). Speech recognition
    also writes a made-up name in many ways ("Hey Fickety", "Hey for kitty"). So if the
    detector `woke` on this speech, an opening that sounds roughly like the phrase counts too.
    """
    words = [re.escape(w) for w in phrase.lower().split()]
    if not words:
        return text.strip(), False
    pattern = r"\b(?:" + r"\W+".join(words) + r"|" + words[-1] + r")\b[\W_]*"
    matches = list(re.finditer(pattern, text, flags=re.IGNORECASE))
    if matches:
        end = matches[-1].end()
        before = text[:matches[-1].start()].strip(" ,")
        just_the_name = matches[-1].group().lower().startswith(words[-1])
        if not woke and just_the_name and before and end == len(text):  # "What time is it, Fikiti?"
            return before + (text[-1] if text[-1] in ".?!" else ""), True
    else:
        end = _sounds_like(text, phrase) if woke else _misspelled_name(text, phrase)
    if not end:
        return text.strip(), False
    rest = text[end:].strip()
    return (rest[:1].upper() + rest[1:]), True


def _misspelled_name(text: str, phrase: str) -> int:
    """Where the name ends if `text` opens with it under another spelling: "Fikitty, what time is it?"

    Nothing else backs this up, unlike when the detector woke, so it has to sound exactly right.
    """
    first = re.match(r"[\W_]*([A-Za-z]+)[\W_]*", text)
    return first.end() if first and _sound(first[1].lower()) == _sound(phrase.lower().split()[-1]) else 0


def _sounds_like(text: str, phrase: str, cutoff: float = 0.6) -> int:
    """Where an opening that sounds like `phrase` ends in `text`, or 0 if it doesn't start that way."""
    found = list(re.finditer(r"[A-Za-z']+", text))[:5]
    if len(phrase.split()) < 2 or not found:
        return 0
    hey, name = phrase.lower().split(maxsplit=1)
    if found[0].group().lower() in _HEYS:
        target, first = _sound(name.replace(" ", "")), 1
    else:  # perhaps both run together in one word: "Heifiqi, what time is it?"
        target, first, found, cutoff = _sound(hey + name.replace(" ", "")), 0, found[:1], max(cutoff, 0.7)
    best, end = cutoff, 0
    for n in range(first + 1, len(found) + 1):
        heard = _sound("".join(m.group().lower() for m in found[first:n]))
        score = difflib.SequenceMatcher(None, target, heard).ratio()
        if score > best:
            best, end = score, found[n - 1].end()
    return end and end + len(re.match(r"[\W_]*", text[end:]).group())


def _sound(word: str) -> str:
    """A rough spelling by sound, so "fickety", "fakidi" and "for kitty" come out close to "fikiti"."""
    for old, new in (("ph", "f"), ("ck", "k"), ("qu", "k"), ("c", "k"), ("q", "k"), ("g", "k"), ("d", "t"),
                     ("or", "i"), ("er", "i"), ("ee", "i"), ("ea", "i"), ("ie", "i"), ("y", "i"), ("e", "i"), ("a", "i")):
        word = word.replace(old, new)
    return re.sub(r"(.)\1+", r"\1", word)

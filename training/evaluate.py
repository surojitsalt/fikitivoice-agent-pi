"""Step 4: test a wake word model on voices, phrases and conversation it never trained on.

    evaluate.py MODEL.onnx KOKORO_FOLDER

It runs fikiti's own WakeWordDetector, just as live audio does. The test recordings are made the
first time (training/data/test) and reused after that, so models can be compared.
"""

import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from clips import DATA, FIKITI, HELD_OUT, MAC_SPELLINGS, conversation, mac_say, mac_voices, write_wav
from features import RATE, load
from fikiti.wake import CHUNK, WakeWordDetector

TEST = DATA / "test"
THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
# None of these may be in SIMILAR in clips.py.
SIMILAR = [
    "Hey, thick city", "Hey, if it's free", "Hey Frederica", "Hey, fake it easy", "Hey, fit key", "They pick a tea",
    "Hey Fatima", "Hey, fetch it please", "Hey, for cookies", "Hey Philippa", "Hey, fix the tea", "A thrifty keeper",
    "Hey, vacate it", "Hey, flick the key", "Hey Federica", "Hey, look at me", "Hey Alexa", "Hey Cortana",
    "Hey, big kitty cat", "Hey, speak easily", "Hey, we can eat", "Hey, forgive me", "Hey, figs and tea",
    "Hey, freaky tea", "Hey, Vic eats", "They freaked me out", "Hey Phil, get tea", "Hey, thick and creamy",
    "Hey, the kitty", "Hey Rafiki",
]


def make_test_set(kokoro_folder: Path) -> None:
    from kokoro_onnx import Kokoro
    from scipy.signal import resample_poly

    kokoro = Kokoro(str(kokoro_folder / "kokoro-v1.0.onnx"), str(kokoro_folder / "voices-v1.0.bin"))
    rng, voices = random.Random(77), sorted(HELD_OUT)

    def speak(path: Path, text: str, voice: str, phonemes: bool) -> None:
        audio, _ = kokoro.create(text, voice=voice, speed=rng.uniform(0.85, 1.25), is_phonemes=phonemes,
                                 lang="en-gb" if voice[0] == "b" else "en-us")
        write_wav(path, resample_poly(audio, 2, 3))

    for voice in voices:
        for i, name in enumerate(rng.sample(FIKITI, 5)):
            speak(TEST / f"positive/{voice}_{i}.wav", "hˈeɪ " + name, voice, True)
    for i, text in enumerate(SIMILAR):
        for voice in rng.sample(voices, 8):
            speak(TEST / f"similar/{i:02d}_{voice}.wav", text, voice, False)
    mac, words = mac_voices()[1], conversation(480, seed=4242).split()
    pages = [" ".join(words[i:i + 900]) for i in range(0, len(words), 900)]
    jobs = [(TEST / f"positive/mac_{v}_{i}.wav", v, text, 175) for v in mac for i, text in enumerate(MAC_SPELLINGS)]
    jobs += [(TEST / f"talk/{i:03d}.wav", mac[i % len(mac)], page, 150 + (i * 37) % 70) for i, page in enumerate(pages)]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda job: mac_say(*job), jobs))


def scores(detector: WakeWordDetector, audio: np.ndarray) -> np.ndarray:
    detector.reset()
    found = []
    for i in range(0, len(audio) - CHUNK + 1, CHUNK):
        detector(audio[i:i + CHUNK])
        found.append(detector.last_score)
    return np.array(found)


def in_noise(audio: np.ndarray, snr: float, rng: np.random.Generator) -> np.ndarray:
    audio = np.concatenate([np.zeros(24_000, np.float32), audio, np.zeros(12_800, np.float32)])
    n = len(audio)
    noise = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) / np.maximum(np.arange(n // 2 + 1), 50) ** 0.5, n)
    loudness = np.sqrt(np.mean(audio[np.abs(audio) > 1e-4] ** 2))
    return (audio + noise / np.sqrt(np.mean(noise**2)) * loudness * 10 ** (-snr / 20)).astype(np.float32)


def wakes(score: np.ndarray, threshold: float) -> int:
    """Separate wake-ups: scores above the threshold within 2 s of each other are the same one."""
    hits = np.flatnonzero(score >= threshold)
    return len(hits) and 1 + int((np.diff(hits) > 25).sum())


def main() -> None:
    if not (TEST / "talk").exists():
        print("making the test recordings…", flush=True)
        make_test_set(Path(sys.argv[2]))
    detector, rng = WakeWordDetector(sys.argv[1], threshold=2), np.random.default_rng(1)
    print(f"{'threshold':38}", *[f"{t:5}" for t in THRESHOLDS])
    positive = sorted((TEST / "positive").glob("*.wav"))
    for snr, label in ((40, "quiet room"), (10, "noisy room"), (3, "very noisy room")):
        best = np.array([scores(detector, in_noise(load(f), snr, rng)).max() for f in positive])
        print(f"{f'caught, {label} (of {len(best)})':38}", *[f"{(best >= t).mean():5.0%}" for t in THRESHOLDS])
    similar = sorted((TEST / "similar").glob("*.wav"))
    best = np.array([scores(detector, in_noise(load(f), 30, rng)).max() for f in similar])
    print(f"{f'woken by similar phrases (of {len(best)})':38}", *[f"{(best >= t).sum():5}" for t in THRESHOLDS])
    talk = [load(f) for f in sorted((TEST / "talk").glob("*.wav"))]
    runs, hours = [scores(detector, a) for a in talk], sum(map(len, talk)) / RATE / 3600
    print(f"{f'woken in {hours:.1f} h of conversation':38}", *[f"{sum(wakes(r, t) for r in runs):5}" for t in THRESHOLDS])


if __name__ == "__main__":
    main()

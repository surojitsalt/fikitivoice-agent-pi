"""Step 2: turn the recordings into training examples.

    features.py PART PARTS      (run PARTS of these side by side to use more processor cores)

Each clip is made to sound like a real room first: echo, a microphone's uneven tone,
background noise, music or chatter, and someone talking just before or after. Then it goes
through the same two models, in the same 80 ms steps, as live audio does in fikiti/wake.py.
An example is the last 16 features (1.3 s), and whether "hey Fikiti" has just ended.
"""

import random
import sys
import wave
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from fikiti.wake import CHUNK, Features

DATA = Path(__file__).parent / "data"
RATE = 16_000
POSITIVE, PARTIAL, PHRASE, TALK, NOISE = range(5)  # kinds of example; only the first should wake it

_live = Features()


def load(path) -> np.ndarray:
    with wave.open(str(path)) as f:
        return np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768


def windows(audio: np.ndarray) -> np.ndarray:
    """What WakeWordDetector shows its model after each 80 ms chunk of `audio`, starting from a reset."""
    _live.reset()
    quiet_mels, quiet_features = _live.mels, _live.window
    pcm = np.round(np.clip(audio[:len(audio) // CHUNK * CHUNK], -1, 1) * 32767).astype(np.float32)
    # One chunk at a time, as live: the spectrogram model gives different answers for a batch.
    mels = np.concatenate([quiet_mels[8:], *[_live.spectrogram(chunk) for chunk in pcm.reshape(-1, CHUNK)]])
    blocks = sliding_window_view(mels, 76, axis=0)[::8].transpose(0, 2, 1).astype(np.float32)
    found = [quiet_features[1:], *[_live.embed(blocks[i:i + 256]) for i in range(0, len(blocks), 256)]]
    return sliding_window_view(np.concatenate(found), 16, axis=0).transpose(0, 2, 1)


class Room:
    """Makes clean recordings sound like they were picked up by a microphone across a real room."""

    def __init__(self, seed: int, talk: list[np.ndarray]) -> None:
        self.rng, self.np, self.talk = random.Random(seed), np.random.default_rng(seed), talk

    def chatter(self, seconds: float) -> np.ndarray:
        clip, n = self.rng.choice(self.talk), int(seconds * RATE)
        start = self.rng.randrange(len(clip) - n - 1)
        part = clip[start:start + n]
        return part / (np.abs(part).max() + 1e-6)

    def noise(self, n: int) -> np.ndarray:
        kind = self.rng.random()
        if kind < 0.6:  # hiss, hum or rumble
            tilt = np.maximum(np.arange(n // 2 + 1), 20) ** self.rng.choice([0, 0.5, 1, 1])
            x = np.fft.irfft(np.fft.rfft(self.np.standard_normal(n)) / tilt, n)
        elif kind < 0.8:  # people talking
            x = sum(np.resize(self.rng.choice(self.talk)[self.rng.randrange(400_000):][:n], n)
                    for _ in range(self.rng.randint(1, 4)))
        else:  # something like music
            t, x, beat = np.arange(n) / RATE, np.zeros(n), self.rng.uniform(0.25, 0.7)
            for j in range(int(t[-1] / beat) + 1):
                pitch = 110 * 2 ** (self.rng.randint(0, 30) / 12)
                envelope = (t >= j * beat) * np.exp(-np.maximum(t - j * beat, 0) * self.rng.uniform(1, 6))
                x += sum(envelope * np.sin(2 * np.pi * pitch * h * t) / h for h in (1, 1.26, 1.5, 2, 3))
        return (x / _loudness(x)).astype(np.float32)

    def __call__(self, audio: np.ndarray, snr: float) -> np.ndarray:
        from scipy.signal import fftconvolve

        rng = self.rng
        if rng.random() > 0.35:  # echo
            n = int(RATE * rng.uniform(0.1, 0.6))
            echo = self.np.standard_normal(n) * np.exp(-np.arange(n) / n * 6.9)
            echo *= rng.uniform(0.05, 0.45) / np.sqrt(np.sum(echo**2))
            echo[0] = 1
            audio = fftconvolve(audio, echo)[:len(audio)]
        spectrum, hz = np.fft.rfft(audio), np.fft.rfftfreq(len(audio), 1 / RATE)
        gain = np.interp(hz, [0, 200, 500, 1500, 4000, 8000], self.np.normal(0, 4, 6))  # the microphone's tone
        if rng.random() < 0.2:  # a small one that can't hear low notes
            gain = np.where(hz < rng.uniform(100, 350), -25, gain)
        audio = np.fft.irfft(spectrum * 10 ** (gain / 20), len(audio))
        loud = audio[np.abs(audio) > 1e-4]
        audio = audio + self.noise(len(audio)) * _loudness(loud if len(loud) else audio) * 10 ** (-snr / 20)
        return (audio / np.abs(audio).max() * 10 ** rng.uniform(-1.6, -0.05)).astype(np.float32)


def _loudness(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2))) + 1e-9


def _trim(audio: np.ndarray) -> np.ndarray:
    level = np.convolve(np.abs(audio), np.ones(160) / 160, "same")
    loud = np.flatnonzero(level > 0.02 * level.max())
    return audio[loud[0]:loud[-1] + 1]


def main() -> None:
    part, parts = int(sys.argv[1]), int(sys.argv[2])
    mine = lambda folder: sorted((DATA / folder).glob("*.wav"))[part::parts]  # noqa: E731
    # A quarter of the conversation is plenty for background chatter, and all of it wouldn't fit in memory.
    background = [load(f) for f in sorted((DATA / "talk").glob("*.wav"))[::4]]
    room = Room(part, [a for a in background if len(a) > 60 * RATE])
    rng, examples, kinds = room.rng, [], []

    def add(seen: np.ndarray, chunks, kind: int) -> None:
        for i in chunks:
            examples.append(seen[i].astype(np.float16))
            kinds.append(kind)

    def add_phrase(path: Path, wakes: bool, copies: int) -> None:
        clip = load(path)
        if len(clip) < RATE // 5 or np.abs(clip).max() < 0.01:
            return
        clip = _trim(clip)
        clip = clip / np.abs(clip).max()
        for _ in range(copies):
            lead = rng.uniform(0.3, 2.1)
            before, after = np.zeros(int(lead * RATE), np.float32), np.zeros(RATE, np.float32)
            if rng.random() < 0.3:
                talk = room.chatter(lead - 0.25) * rng.uniform(0.3, 1)
                before[:len(talk)] = talk
            if rng.random() < 0.5:  # the question, in the same breath
                gap, talk = int(rng.uniform(0.03, 0.4) * RATE), room.chatter(0.5) * rng.uniform(0.5, 1)
                after[gap:gap + len(talk)] = talk
            seen = windows(room(np.concatenate([before, clip, after]), snr=rng.uniform(0, 32)))
            start, end = len(before) / CHUNK, (len(before) + len(clip)) / CHUNK
            if wakes:
                last = int(np.ceil(end)) - 1  # the chunk in which the phrase ends
                add(seen, range(last, last + 4), POSITIVE)
                add(seen, range(int(start + (end - start) * 0.55))[-6::2], PARTIAL)  # half said so far
            else:
                add(seen, range(int(start + (end - start) * 0.4), min(len(seen), int(end) + 5)), PHRASE)
                add(seen, range(0, int(start), 5), PHRASE)

    for path in mine("positive"):
        add_phrase(path, True, copies=6 if path.name.startswith("mac") else 3)
    for path in mine("similar"):
        add_phrase(path, False, copies=3)
    for path in mine("phrases"):
        add_phrase(path, False, copies=2)
    for path in mine("talk"):
        audio, n = load(path), 20 * RATE
        for i in range(0, len(audio) - n, n):
            seen = windows(room(audio[i:i + n], snr=rng.uniform(3, 40)))
            add(seen, range(len(seen)), TALK)
    for _ in range(90 // parts):
        seen = windows((room.noise(20 * RATE) * 10 ** rng.uniform(-3.5, -0.7)).clip(-1, 1).astype(np.float32))
        add(seen, range(0, len(seen), 2), NOISE)

    np.savez(DATA / f"examples{part}.npz", examples=np.array(examples), kinds=np.array(kinds, np.int8))
    print(f"part {part}: {len(examples)} examples, by kind {np.bincount(kinds)}")


if __name__ == "__main__":
    main()

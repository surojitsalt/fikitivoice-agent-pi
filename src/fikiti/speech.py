"""Speak text while it is still streaming in.

Sentences are synthesized one at a time on a worker thread and queued on the
audio player, so the first sentence plays while later ones are still being
generated and synthesized.
"""

from __future__ import annotations

import queue
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Protocol

import numpy as np

from .audio import AudioPlayer
from .config import TTSConfig
from .text import clean_for_speech


class Synthesizer(Protocol):
    sample_rate: int

    def synthesize(self, text: str) -> np.ndarray: ...


_CLOSERS = "\"'”’)]"


class Speaker:
    def __init__(
        self,
        tts: Synthesizer,
        player: AudioPlayer,
        sentence_pause: float = 0.15,
        clause_pause: float = 0.05,
        warm_up: bool = False,
    ) -> None:
        self._tts = tts
        self._player = player
        self._warm_up = warm_up
        self._ready = threading.Event()
        self._startup_error: Exception | None = None
        # Kokoro trims silence from each clip, so add a pause that fits how the chunk ends.
        # A chunk cut mid-clause (the short first chunk of a reply) gets none.
        self._sentence_pause = np.zeros(int(sentence_pause * tts.sample_rate), dtype=np.float32)
        self._clause_pause = np.zeros(int(clause_pause * tts.sample_rate), dtype=np.float32)
        self._queue: queue.Queue[tuple[int, str] | None] = queue.Queue()
        self._lock = threading.Lock()
        self._generation = 0  # bumped by stop(); queued work from older generations is dropped
        self._pending = 0  # sentences queued or being synthesized
        self._worker = threading.Thread(target=self._run, name="fikiti-tts", daemon=True)
        self._worker.start()

    def wait_ready(self) -> None:
        """Block until warm-up is done; re-raise it if it failed."""
        self._ready.wait()
        if self._startup_error:
            raise self._startup_error

    def say(self, text: str) -> None:
        text = clean_for_speech(text)
        if not text:
            return
        with self._lock:
            self._pending += 1
            item = (self._generation, text)
        self._queue.put(item)

    def stop(self) -> None:
        """Cancel everything: queued sentences, the one being synthesized, and current audio."""
        with self._lock:
            self._generation += 1
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is None:  # close() is shutting the worker down; leave that request in place
                self._queue.put(None)
                break
            with self._lock:
                self._pending -= 1
        self._player.stop()

    @property
    def busy(self) -> bool:
        self._player.check()  # reconnects a vanished output device rather than waiting forever
        return self.talking

    @property
    def talking(self) -> bool:
        """Like `busy`, but never touches the audio device: safe to ask from another thread."""
        with self._lock:
            return self._pending > 0 or self._player.is_playing

    def wait(self) -> None:
        """Block until everything said so far has been played (Ctrl-C still works)."""
        while self.busy:
            time.sleep(0.02)

    def play_sound(self, samples: np.ndarray) -> None:
        """Queue a non-speech sound (at the TTS sample rate) behind anything already playing."""
        self._player.play(samples)

    @property
    def sample_rate(self) -> int:
        return self._tts.sample_rate

    def start_turn(self) -> None:
        self._player.first_sound_at = None

    @property
    def first_sound_at(self) -> float | None:
        return self._player.first_sound_at

    def close(self) -> None:
        self.stop()
        self._queue.put(None)
        self._worker.join(timeout=5)

    def _pause_after(self, text: str) -> np.ndarray:
        end = text.rstrip(_CLOSERS)[-1:]
        if end in (".", "!", "?", "…"):
            return self._sentence_pause
        if end in (",", ";", ":", "-", "–", "—"):
            return self._clause_pause
        return self._sentence_pause[:0]

    def _run(self) -> None:
        if self._warm_up:
            # The first inference on any thread is ~3x slower (≈900 vs 275 ms for a short
            # phrase on an M1 Max), so pay that here rather than on the first reply.
            try:
                self._tts.synthesize("Hello.")
            except Exception as e:
                self._startup_error = e
        self._ready.set()

        while (item := self._queue.get()) is not None:
            generation, text = item
            try:
                if generation != self._generation:
                    continue
                audio = self._tts.synthesize(text)
                with self._lock:
                    if generation == self._generation:  # not stopped while we were synthesizing
                        self._player.play(np.concatenate([audio, self._pause_after(text)]))
            except Exception as e:  # keep talking even if one sentence fails
                print(f"\n[speech error: {type(e).__name__}: {e}]", file=sys.stderr)
            finally:
                with self._lock:
                    self._pending -= 1


@contextmanager
def open_speaker(cfg: TTSConfig, warm_up: bool = True) -> Iterator[Speaker]:
    """Load Kokoro, open the default output device, and yield a ready Speaker."""
    from .tts import KokoroTTS

    tts = KokoroTTS(cfg)
    with AudioPlayer(tts.sample_rate) as player:
        speaker = Speaker(tts, player, warm_up=warm_up)
        try:
            speaker.wait_ready()
            yield speaker
        finally:
            speaker.close()

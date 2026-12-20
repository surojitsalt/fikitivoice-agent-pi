import sys
import time
import types

import numpy as np
import pytest

from fikiti import audio
from fikiti.audio import RETRY_SECONDS, STALL_SECONDS, AudioPlayer, Devices, MicStream, Recorder, resample

RATE = 100


# ---------------------------------------------------------------- AudioPlayer




def pull(player: AudioPlayer, frames: int) -> np.ndarray:
    out = np.full((frames, 1), 9.0, dtype=np.float32)  # junk, so we can see it was overwritten
    player._callback(out, frames, None, None)
    return out[:, 0]


def test_player_plays_clips_back_to_back_then_silence():
    player = AudioPlayer(RATE)
    assert not player.is_playing
    player.play(np.array([1, 2, 3], dtype=np.float32))
    player.play(np.array([4, 5], dtype=np.float32))
    assert player.is_playing

    assert pull(player, 4).tolist() == [1, 2, 3, 4]
    assert player.is_playing
    assert pull(player, 4).tolist() == [5, 0, 0, 0]
    assert not player.is_playing
    assert pull(player, 2).tolist() == [0, 0]


def test_player_stop_silences_immediately():
    player = AudioPlayer(RATE)
    player.play(np.ones(100, dtype=np.float32))
    pull(player, 10)
    player.stop()
    assert not player.is_playing
    assert pull(player, 10).tolist() == [0] * 10


def test_player_records_when_sound_first_starts():
    player = AudioPlayer(RATE)
    pull(player, 4)
    assert player.first_sound_at is None  # silence doesn't count

    player.play(np.ones(2, dtype=np.float32))
    before = time.perf_counter()
    pull(player, 4)
    first = player.first_sound_at
    assert first is not None and first >= before

    player.play(np.ones(2, dtype=np.float32))
    pull(player, 4)
    assert player.first_sound_at == first  # only the first sound of a turn is recorded


# ---------------------------------------------------------------- Recorder


class FakePortAudioError(Exception):
    pass


class FakeInputStream:
    def __init__(self, samplerate, callback, supported, **kw):
        if samplerate not in supported:
            raise FakePortAudioError(f"Invalid sample rate {samplerate}")
        self.samplerate = samplerate
        self.callback = callback
        self.state = "open"

    def start(self):
        self.state = "started"

    def stop(self):
        self.state = "stopped"

    def abort(self):
        self.state = "aborted"

    def close(self):
        self.state = "closed"


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def fake_sounddevice(monkeypatch, clock):
    """A stand-in for sounddevice so no real microphone or speaker is opened.

    `sd.available = False` makes every new stream fail to open, as when a device has gone.
    """
    sd = types.SimpleNamespace(PortAudioError=FakePortAudioError, supported={16_000}, streams=[],
                               outputs=[], rescans=0, available=True)

    def input_stream(**kw):
        if not sd.available:
            raise FakePortAudioError("Device unavailable")
        stream = FakeInputStream(supported=sd.supported, **kw)
        sd.streams.append(stream)
        return stream

    def output_stream(**kw):
        if not sd.available:
            raise FakePortAudioError("Device unavailable")
        stream = FakeInputStream(supported={kw["samplerate"]}, **kw)
        sd.outputs.append(stream)
        return stream

    def rescan():
        sd.rescans += 1

    sd.InputStream, sd.OutputStream = input_stream, output_stream
    sd._terminate, sd._initialize = (lambda: None), rescan
    sd.query_devices = lambda device, kind: {"default_samplerate": 48_000.0}
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    notices = []
    monkeypatch.setattr(audio, "devices", Devices(notify=notices.append, clock=clock))
    sd.notices = notices
    return sd


def feed(stream, samples):
    stream.callback(np.asarray(samples, dtype=np.float32).reshape(-1, 1), len(samples), None, None)


def test_recorder_captures_until_stopped_and_closes_the_mic(fake_sounddevice):
    rec = Recorder(sample_rate=16_000)
    rec.start()
    stream = fake_sounddevice.streams[0]
    assert rec.recording and stream.state == "started"
    feed(stream, [0.1, 0.2])
    feed(stream, [0.3])

    audio = rec.stop()
    assert audio.tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert audio.dtype == np.float32
    assert not rec.recording and stream.state == "closed"


def test_recorder_falls_back_to_the_device_rate_and_resamples(fake_sounddevice):
    fake_sounddevice.supported = {48_000}
    rec = Recorder(sample_rate=16_000)
    rec.start()
    stream = fake_sounddevice.streams[-1]
    assert stream.samplerate == 48_000
    feed(stream, np.ones(4800))  # 0.1 s at 48 kHz
    assert len(rec.stop()) == 1600  # 0.1 s at 16 kHz


def test_recorder_keeps_at_most_max_seconds(fake_sounddevice):
    rec = Recorder(sample_rate=16_000, max_seconds=0.001)  # 16 frames
    rec.start()
    stream = fake_sounddevice.streams[0]
    feed(stream, np.ones(10))
    assert not rec.truncated
    feed(stream, np.ones(10))
    feed(stream, np.ones(10))
    assert rec.truncated
    assert len(rec.stop()) == 16


def test_recorder_starts_fresh_each_time(fake_sounddevice):
    rec = Recorder(sample_rate=16_000)
    rec.start()
    feed(fake_sounddevice.streams[-1], [0.5])
    rec.stop()
    rec.start()
    assert rec.stop().size == 0


def test_resample():
    assert len(resample(np.ones(4800), 48_000, 16_000)) == 1600
    assert resample(np.full(300, 0.25), 24_000, 16_000).tolist() == pytest.approx([0.25] * 200)
    same = np.arange(5, dtype=np.float32)
    assert resample(same, 16_000, 16_000).tolist() == same.tolist()
    assert resample(np.zeros(0), 48_000, 16_000).size == 0


# ---------------------------------------------------------------- MicStream


def test_mic_stream_delivers_fixed_size_frames(fake_sounddevice):
    with MicStream(frame_size=4) as mic:
        stream = fake_sounddevice.streams[0]
        assert stream.state == "started"
        feed(stream, [1, 2, 3])
        feed(stream, [4, 5, 6])
        assert mic.read(timeout=0.01).tolist() == [1, 2, 3, 4]
        assert mic.read(timeout=0.01) is None  # only two samples left
        feed(stream, [7, 8])
        assert mic.read(timeout=0.01).tolist() == [5, 6, 7, 8]
    assert stream.state == "closed"


def test_mic_stream_pause_discards_audio(fake_sounddevice):
    mic = MicStream(frame_size=2)
    mic.start()
    stream = fake_sounddevice.streams[0]
    feed(stream, [1, 2])
    mic.pause()
    feed(stream, [3, 4])  # Fikiti is talking: ignored
    assert mic.read(timeout=0.01) is None
    mic.resume()
    feed(stream, [5, 6])
    assert mic.read(timeout=0.01).tolist() == [5, 6]


def test_mic_stream_ignores_audio_just_after_resuming(fake_sounddevice):
    clock = [100.0]
    mic = MicStream(frame_size=2, clock=lambda: clock[0])
    mic.start()
    stream = fake_sounddevice.streams[0]
    mic.pause()
    mic.resume(delay=0.3)
    clock[0] = 100.2
    feed(stream, [1, 2])  # still inside the echo window
    clock[0] = 100.31
    feed(stream, [3, 4])
    assert mic.read(timeout=0.01).tolist() == [3, 4]


def test_mic_stream_falls_back_to_the_device_rate(fake_sounddevice):
    fake_sounddevice.supported = {48_000}
    mic = MicStream(frame_size=512)
    mic.start()
    stream = fake_sounddevice.streams[0]
    assert stream.samplerate == 48_000
    feed(stream, np.ones(1536))
    assert len(mic.read(timeout=0.01)) == 512


# ---------------------------------------------------------------- reconnecting vanished devices


def test_a_silent_mic_stream_is_reconnected(fake_sounddevice, clock):
    mic = MicStream(frame_size=2, clock=clock)
    mic.start()
    old = fake_sounddevice.streams[0]
    clock.now += 1.0
    assert mic.read(timeout=0.01) is None
    assert fake_sounddevice.rescans == 0  # a short gap is normal

    clock.now += STALL_SECONDS  # no callbacks at all: the mic was unplugged
    assert mic.read(timeout=0.01) is None
    assert fake_sounddevice.rescans == 1
    new = fake_sounddevice.streams[-1]
    assert old.state == "closed" and new is not old and new.state == "started"
    assert fake_sounddevice.notices == ["audio devices changed; reconnected"]
    feed(new, [1, 2])
    assert mic.read(timeout=0.01).tolist() == [1, 2]


def test_reconnecting_is_rate_limited_and_keeps_retrying(fake_sounddevice, clock):
    mic = MicStream(frame_size=2, clock=clock)
    mic.start()
    fake_sounddevice.available = False
    clock.now += STALL_SECONDS + 1
    mic.read(timeout=0.01)
    assert fake_sounddevice.rescans == 1
    assert fake_sounddevice.notices[-1] == "an audio device isn't available; will keep trying"

    mic.read(timeout=0.01)
    assert fake_sounddevice.rescans == 1  # not again straight away

    fake_sounddevice.available = True  # plugged back in
    clock.now += RETRY_SECONDS
    mic.read(timeout=0.01)
    assert fake_sounddevice.rescans == 2 and fake_sounddevice.streams[-1].state == "started"


def test_recovering_reopens_every_stream(fake_sounddevice, clock):
    mic, player = MicStream(clock=clock), AudioPlayer(24_000, clock=clock)
    mic.start()
    player.start()
    audio.devices.recover(force=True)
    assert len(fake_sounddevice.streams) == 2 and len(fake_sounddevice.outputs) == 2
    assert fake_sounddevice.outputs[0].state == "closed" and fake_sounddevice.outputs[1].state == "started"


def test_stalled_speaker_reconnects_then_gives_up_rather_than_hang(fake_sounddevice, clock):
    player = AudioPlayer(24_000, clock=clock)
    player.start()
    player.play(np.ones(48_000, dtype=np.float32))
    player.check()
    assert fake_sounddevice.rescans == 0  # still playing normally

    clock.now += STALL_SECONDS + 0.1
    player.check()  # the output device vanished: reconnect
    assert fake_sounddevice.rescans == 1 and player.is_playing

    clock.now += max(STALL_SECONDS, RETRY_SECONDS) + 0.1
    player.check()  # still no sound: drop the audio so nobody waits forever
    assert not player.is_playing


def test_idle_speaker_is_left_alone(fake_sounddevice, clock):
    player = AudioPlayer(24_000, clock=clock)
    player.start()
    clock.now += 60
    player.check()
    assert fake_sounddevice.rescans == 0


def test_push_to_talk_rescans_once_if_the_mic_wont_open(fake_sounddevice, monkeypatch):
    calls = {"n": 0}
    real = audio.open_input

    def flaky_open(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise FakePortAudioError("Device unavailable")
        return real(*args, **kwargs)

    monkeypatch.setattr(audio, "open_input", flaky_open)
    rec = Recorder()
    rec.start()
    assert fake_sounddevice.rescans == 1 and rec.recording


def test_only_one_thread_reconnects_at_a_time(fake_sounddevice):
    audio.devices._recovering.acquire()  # another thread is mid-recovery
    try:
        assert audio.devices.recover(force=True) is False
        assert fake_sounddevice.rescans == 0
    finally:
        audio.devices._recovering.release()
    assert audio.devices.recover(force=True) is True

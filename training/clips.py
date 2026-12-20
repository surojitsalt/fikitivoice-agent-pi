"""Step 1: make the practice recordings, all with computer voices. Needs a Mac.

    clips.py KOKORO_FOLDER      (the folder with kokoro-v1.0.onnx and voices-v1.0.bin)

Writes 16 kHz clips under training/data:
    positive/  "hey Fikiti", pronounced every way people are likely to say it
    similar/   phrases that sound like it
    phrases/   short everyday phrases, commands and "hey <something else>"
    talk/      hours of made-up conversation

HELD_OUT voices are never used here, so that evaluate.py can test on voices the model
hasn't heard.
"""

import random
import re
import subprocess
import sys
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
KOKORO_CLIPS, MAC_CLIPS = 3000, 1500
WRITING_SECONDS = 1500  # time spent writing conversation: about 14 hours of speech on an M1 Max
HELD_OUT = {"af_bella", "af_river", "am_eric", "am_puck", "bf_lily", "bm_daniel", "am_onyx", "af_kore",
            "hf_beta", "hm_psi", "if_sara", "bf_alice"}  # Kokoro's; for macOS see mac_voices()
HELD_OUT_MAC = ["Samantha", "Daniel", "Rishi", "Karen", "Moira", "Tessa"]
NOVELTY = {"Bad News", "Bahh", "Bells", "Boing", "Bubbles", "Cellos", "Good News", "Jester", "Organ", "Superstar",
           "Trinoids", "Wobble", "Zarvox", "Whisper"}

# "Fikiti" has no official pronunciation, so cover them all: FIK-i-tee, fi-KEE-tee, FEE-kee-tee...
HEY = ["hˈeɪ", "hˈeɪ", "hˈeɪ,", "heɪ", "hˈɛɪ"]
FIKITI = ["fɪkˈiːti", "fɪkˈiːɾi", "fˈɪkɪti", "fˈɪkɪɾi", "fiːkˈiːti", "fiːkˈiːɾi", "fˈiːkiːti", "fˈiːkiːɾi",
          "fˈɪkiːti", "fˈiːkɪti", "fɪkˈɪti", "fɪkˈiːtiː", "fˈiːkˈiːtˈiː", "fɪkiːtˈiː"]
MAC_SPELLINGS = ["Hey Fikiti", "Hey Fickity", "Hey Fee Keetee", "Hey Fikeety!"]
SIMILAR = [
    "Hey kitty", "Hey Vicky", "Hey Nikki", "Hey Ricky", "Hey Fiji", "Hey Siri", "Hey Jarvis", "Hey Frankie",
    "Hey freaky", "Hey Kiki", "Hey teacher", "Fix it", "Hey Becky", "Hey, pick it up", "Hey sticky", "Hey there",
    "Hey, what is it", "Okay, fine", "Hey Felicity", "Hey Fifi", "Hey Mickey", "Hey Monique", "Hey, fifty",
    "Hey fifteen", "Hey, figure it out", "Hey, for kitty", "Hey pretty", "Hey city", "Hey, feel free",
    "Hey, forget it", "Hey, thick tea", "Hey, see kitty", "A faculty meeting", "The velocity", "Hey Pikachu",
    "Hey, freak out", "Felicity", "fickle tea", "Hey big city", "Hey Katie", "Hey for Katie", "They speak it",
    "A ticket", "Hey Wikipedia", "Hey Vikings", "Hey Google", "Hey, fishy", "Hey Vic, hit it", "Hey, we keep it",
    "If he can eat it", "Hey Phoebe", "hey fellas", "Hey, the key", "Hey, be quiet", "pay the fee", "Hay feeder",
    "Hey fee", "Hey quickie", "Hey fiction", "Hey, physically",
]
COMMANDS = [
    "what time is it", "set a timer for {n} minutes", "what is {n} times {m}", "turn it up", "turn the volume down",
    "what's the date today", "cancel the timer", "tell me a joke", "open the browser", "stop", "who wrote {w}",
    "what is a {w}", "how do you spell {w}", "play some music", "good morning", "thank you", "never mind",
    "how far is the moon", "remind me to buy {w}", "call {w}", "what does {w} mean", "is it {n} or {m}",
    "tell me about {w}",
]
PEOPLE = [
    "two friends", "a parent and a teenager", "two colleagues", "a couple cooking dinner",
    "a customer and a shopkeeper", "a doctor and a patient", "neighbours over the fence",
    "a radio host and a guest", "a football commentator and a pundit", "a teacher and a class",
    "grandparents and a child", "people in a car", "flatmates", "a podcast about history",
    "a family playing a board game", "someone on a long phone call",
]
SUBJECTS = [
    "weekend plans", "fixing a broken sink", "a film they both saw", "a kitty that ran away", "the price of food",
    "learning guitar", "a trip to Italy", "hockey and cricket", "a noisy party next door", "moving house",
    "coffee and tea", "gardening in winter", "a birthday surprise", "a lost key", "school exams",
    "buying a used car", "computers and phones", "the weather this year", "baking bread", "a difficult boss",
    "city traffic", "music from the nineties", "health and exercise", "an old photograph",
]


def write_wav(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16_000)
        f.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())


def mac_say(path: Path, voice: str, text: str, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    command = ["say", "-v", voice, "-r", str(rate), "-o", str(path), "--file-format=WAVE",
               "--data-format=LEI16@16000", text]
    try:
        subprocess.run(command, check=True, timeout=30 + len(text) / 50)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        path.unlink(missing_ok=True)  # `say` now and then hangs for good; one clip more or less is no matter


def mac_voices() -> tuple[list[str], list[str]]:
    """(voices to train on, voices held out), from the English ones on this Mac."""
    listing = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    found = [m.group(1) for line in listing.splitlines() if (m := re.match(r"^(.+?)\s+en_[A-Z]{2}\s+#", line))]
    rest = [v for v in found if v not in NOVELTY and v not in HELD_OUT_MAC]
    return rest[::2], [v for v in HELD_OUT_MAC if v in found] + rest[1::2]


def conversation(seconds: float, seed: int = 7, model: str = "llama3.2:1b") -> str:
    """Everyday conversation, written by the local language model for `seconds`."""
    import ollama

    rng, text, started = random.Random(seed), [], time.monotonic()
    while time.monotonic() - started < seconds:
        prompt = (f"Write a long natural spoken conversation between {rng.choice(PEOPLE)} about {rng.choice(SUBJECTS)}. "
                  "Use casual everyday speech, short and long sentences, people greeting each other with 'hey' "
                  "sometimes. Only the spoken words, no names, no labels, no stage directions.")
        reply = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}],
                            options={"temperature": 1.0, "seed": rng.randint(0, 10**9), "num_predict": 900})
        s = re.sub(r"\([^)]*\)|\[[^]]*\]|\*[^*]*\*", "", reply.message.content)
        s = re.sub(r"(?m)^\s*[A-Z][\w ]{0,20}:\s*", "", s)
        text.append(re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9 ,.'?!\n-]", " ", s)).strip())
    return "\n".join(text)


class Phrases:
    """Random short phrases that aren't the wake word."""

    def __init__(self, rng: random.Random, talk: str) -> None:
        words = [w.strip() for w in open("/usr/share/dict/words")]
        self.rng = rng
        self.words = [w for w in words if 3 <= len(w) <= 9 and w.isalpha()]
        shape = re.compile(r"(?i)^(f|v|th|ph|p|s|t|k|b)[aeiouy]+[a-z]*(k|ck|g|t|d|c)[a-z]*(y|ie|i|ey|ee|ea)$")
        self.rhymes = [w for w in self.words if shape.match(w)]  # roughly the shape of "fikiti"
        self.talk = [s.strip() for s in re.split(r"(?<=[.?!,]) ", talk) if 1 <= len(s.split()) <= 8]

    def __call__(self) -> str:
        rng, r = self.rng, self.rng.random()
        if r < 0.28:
            return rng.choice(self.talk)
        if r < 0.45:
            return rng.choice(COMMANDS).format(n=rng.randint(2, 90), m=rng.randint(2, 90), w=rng.choice(self.words).lower())
        if r < 0.62:
            return "Hey " + rng.choice(self.rhymes)
        if r < 0.75:
            return "Hey " + rng.choice(self.words).lower()
        if r < 0.83:
            return "Hey, " + rng.choice(self.talk).lower()
        if r < 0.93:
            return rng.choice(self.rhymes)
        return rng.choice(["Hi", "Hello", "A", "The", "They", "Okay", "Say", "Pay"]) + " " + rng.choice(self.rhymes)


def main() -> None:
    from kokoro_onnx import Kokoro
    from scipy.signal import resample_poly

    folder, rng = Path(sys.argv[1]), random.Random(0)
    kokoro = Kokoro(str(folder / "kokoro-v1.0.onnx"), str(folder / "voices-v1.0.bin"))
    voices = [v for v in kokoro.get_voices() if v[0] in "abhie" and v[1] in "fm" and v not in HELD_OUT]
    voices += [v for v in kokoro.get_voices() if v.startswith("ff_")]
    weights = [4 if v[0] in "ab" else 1.5 for v in voices]  # mostly American and British English

    def speak(path: Path, text: str, phonemes: bool = False) -> None:
        a, b = rng.choices(voices, weights, k=2)
        mix = rng.choice([1, rng.random(), rng.random()])  # a blend of two voices makes a new one
        style = (mix * kokoro.get_voice_style(a) + (1 - mix) * kokoro.get_voice_style(b)).astype(np.float32)
        try:
            audio, _ = kokoro.create(text, voice=style, speed=rng.uniform(0.75, 1.35),
                                     lang="en-gb" if a[0] == "b" else "en-us", is_phonemes=phonemes)
        except Exception:
            return  # the odd dictionary word has no pronunciation
        write_wav(path, resample_poly(audio, 2, 3))

    print("writing conversation…", flush=True)
    talk = conversation(WRITING_SECONDS)
    words, train_voices = talk.split(), mac_voices()[0]
    pages = [" ".join(words[i:i + 900]) for i in range(0, len(words), 900)]
    phrases = Phrases(rng, talk)
    jobs = [(DATA / f"talk/{i:03d}.wav", train_voices[i % len(train_voices)], page, rng.randint(150, 220))
            for i, page in enumerate(pages)]
    jobs += [(DATA / f"positive/mac_{v}_{i}_{rate}.wav", v, text, rate) for v in train_voices
             for i, text in enumerate(MAC_SPELLINGS) for rate in (140, 175, 215)]
    jobs += [(DATA / f"phrases/mac_{i:05d}.wav", rng.choice(train_voices), phrases(), rng.randint(140, 230))
             for i in range(MAC_CLIPS)]
    print(f"{len(jobs)} clips with macOS voices…", flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda job: mac_say(*job), jobs))
    print("clips with Kokoro voices (the slow part)…", flush=True)
    for i in range(KOKORO_CLIPS):
        speak(DATA / f"positive/{i:05d}.wav",
              f"{rng.choice(HEY)} {rng.choice(FIKITI)}{rng.choice(['', '!', '?', '.', ','])}", phonemes=True)
        speak(DATA / f"phrases/{i:05d}.wav", phrases())
        if i % 2 == 0:
            speak(DATA / f"similar/{i:05d}.wav", rng.choice(SIMILAR))


if __name__ == "__main__":
    main()

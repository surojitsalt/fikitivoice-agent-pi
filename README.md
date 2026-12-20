# Fikiti for the Raspberry Pi

A small voice assistant that runs entirely on a Raspberry Pi. Say "hey Fikiti" and ask. Nothing you say leaves the Pi, and once it's set up it needs no internet.

This is the Pi version of [fikitivoiceagent](https://github.com/surojitsalt/fikitivoiceagent), which runs on a Mac. It does the same things with much smaller models:

| Part | Mac version | Pi version | Size here |
|---|---|---|---|
| Wake word | openWakeWord, "hey Jarvis" | "hey Fikiti", trained for this project | 2.9 MB, included |
| Noticing speech | Silero VAD | Silero VAD | 1.3 MB, included |
| Speech to text | Whisper small | Moonshine tiny | 30 MB download |
| Voice | Kokoro | Piper "Amy" | 21 MB download |
| Language model | llama3.2:1b, 1.3 GB | llama3.2:1b, compressed further | 0.8 GB download |
| Python packages | 1.3 GB | | about 160 MB |

## What you need

- A Raspberry Pi 5 with 4 GB of memory or more is the best choice. A Pi 4 with 4 GB should work too, with slower answers: see [Making it faster](#making-it-faster).
- The **64-bit** Raspberry Pi OS, with or without the desktop.
- A USB microphone (the Pi has no microphone input) and a speaker: USB, HDMI, Bluetooth or, on a Pi 4, the headphone socket.

> **Not yet run on a real Pi.** The whole assistant has been tested on a Mac with these same models. Everything specific to the Pi (volume, opening apps, starting at boot, speed) was written from documentation and tested with stand-ins. `uv run fikiti check` is the first thing to run on yours.

## Setup

On the Pi, in a terminal:

```bash
sudo apt update && sudo apt install -y git libportaudio2
curl -LsSf https://astral.sh/uv/install.sh | sh        # uv, which installs Python packages
curl -fsSL https://ollama.com/install.sh | sh          # Ollama, which runs the language model
ollama pull llama3.2:1b-instruct-q4_K_M
```

Open a new terminal so that `uv` is found, then:

```bash
git clone https://github.com/surojitsalt/fikitivoice-agent-pi.git ~/fikitivoice-agent-pi
cd ~/fikitivoice-agent-pi
uv sync
uv run fikiti download-models   # speech recognition and the voice, about 50 MB
uv run fikiti check             # tests every part, including speaking and listening to itself
```

If `check` shows the wrong microphone or speaker, list them with `uv run python -m sounddevice` and put a part of the right name under `audio:` in `config.yaml`, for example `input_device: USB`.

## Usage

```bash
uv run fikiti --wake               # sleeps until you say "hey Fikiti"
uv run fikiti --hands-free         # always listening: just talk, and pause when you're done
uv run fikiti                      # press Enter to talk, or type; -v shows timings
uv run fikiti --mute               # replies as text only
uv run fikiti --no-mic             # type only, no voice input
uv run fikiti say "Hello there."   # speak some text
uv run fikiti stats                # how long each stage of a turn takes
uv run fikiti ui                   # Fikiti's page in the browser (see below)
```

**Wake word:** with `--wake`, Fikiti ignores everything until it hears "hey Fikiti", and a short chime confirms it. You can say the question in the same breath ("Hey Fikiti, what time is it?") or after the chime. For 8 seconds after each answer it keeps listening, so follow-ups don't need the wake word; then it goes back to sleep. Saying "stop" or "never mind" ends a turn without asking the model. If it misses you, lower `wake.threshold` in `config.yaml`; if it wakes by mistake, raise it.

**Hands-free:** Silero voice detection finds where your speech starts and ends; coughs and background noise are ignored. The thresholds are under `listen:` in `config.yaml`.

**Interrupting:** you can cut Fikiti off mid-answer by saying "hey Fikiti". With USB or Bluetooth headphones, just start talking. `listen.interrupt: auto` picks between those from the output device's name; set it to `speech`, `wake_word` or `off` to choose yourself. Ctrl-C always stops an answer.

## Start with the Pi

This runs Fikiti whenever the Pi is on, waiting for "hey Fikiti":

```bash
mkdir -p ~/.config/systemd/user && cp deploy/fikiti.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now fikiti
sudo loginctl enable-linger $USER       # so it runs without anyone logging in
```

`systemctl --user status fikiti` shows whether it's running, and `journalctl --user -u fikiti -f` what it's doing. After changing `config.yaml`, run `systemctl --user restart fikiti`.

## Web page

`uv run fikiti ui` opens Fikiti in the Pi's browser at `http://127.0.0.1:8765/`, listening hands-free. A large microphone sits in the middle, turns into an ear while you're talking, and shows when Fikiti is thinking or speaking. The conversation appears as chat bubbles below. The buttons at the top switch between the wake word, always listening, and paused, and there's a light and a dark theme.

Options: `--always` or `--paused` to start differently, `--port` to use another port, `--no-browser` to not open the page yourself, and `--demo` to play a scripted conversation with no models or microphone.

The page is only served to the Pi itself, so nobody else on your network can listen in or control it. To see it from another computer, for example when the Pi has no screen, forward it over SSH and open `http://127.0.0.1:8765/` there:

```bash
ssh -L 8765:127.0.0.1:8765 YOUR_USER@raspberrypi.local
```

## Skills

Some requests have to be answered correctly, and a 1B model can't be trusted with them: it makes up the time, gets arithmetic wrong, and claims to open apps or set timers it can't. Fikiti recognizes these with patterns and answers them directly. Everything else goes to the model.

| Skill | Try saying |
|---|---|
| Time and date | "What time is it?", "What's today's date?" |
| Timers and reminders | "Set a timer for 5 minutes", "Remind me in 20 minutes to check the oven", "How much time is left?", "Cancel the timer" |
| Maths | "What's 15 times 23?", "What's 12.5 percent of 80?", "What's the square root of 144?" |
| Apps (with a desktop) | "Open the browser", "Launch VS Code", "Open the terminal" |
| Volume | "Turn it up", "Set the volume to 30 percent", "Mute" |
| Help | "What can you do?" |
| No internet | "What's the weather?", "Find a pizza place nearby": Fikiti says it can't look that up, instead of inventing an answer |

When a timer or reminder goes off, Fikiti plays a chime and says so, in any mode. In hands-free mode it ignores the microphone while announcing, so it doesn't answer itself. Skill answers are added to the conversation history like any other reply, so follow-ups work.

On a set of 32 requests (22 meant for skills, 10 general questions), the pattern matcher got 32 right in under 1 ms each. llama3.2:1b's own tool calling got 17 right at about 0.8 s each. It called `get_time` for every general question, and set "5 minutes" as 5 seconds. The test phrasings were written alongside the patterns, so treat the matcher's score as a best case.

## Making it faster

The language model is the slowest part by far. `uv run fikiti stats` shows where the time goes.

- **Use a smaller language model.** `ollama pull qwen2.5:0.5b`, then set `llm.model: qwen2.5:0.5b` in `config.yaml`. It's half the size (0.4 GB), with weaker answers. This is the first thing to try on a Pi 4.
- **Use the full-precision voice.** The included choice is the smallest, but it can't share its work between processor cores. `vits-piper-en_US-amy-medium.tar.bz2` (67 MB) from [sherpa-onnx's voices](https://github.com/k2-fsa/sherpa-onnx/releases/tag/tts-models) can. Unpack it and point `tts.model_dir` at its folder. Any other English `vits-piper-…` voice there works the same way.
- **Cool the Pi.** It slows itself down when it's hot, and a language model keeps all four cores busy.

## The wake word

`training/` holds what "hey Fikiti" was trained with. You don't need it to use Fikiti. On computer voices it had never heard, it noticed the phrase every time in a quiet room and 96% of the time in a noisy one, and woke by mistake twice in 3.8 hours of nonstop conversation. It hasn't been tested with real people's voices yet; [training/README.md](training/README.md) has the details.

## Logs and recovery

Fikiti writes warnings and errors to `~/.local/state/fikiti/fikiti.log`, and how long each stage of every turn took to `turns.jsonl`. Neither records what was said. Set `log.turns: false` to stop recording timings.

- **Ollama isn't running:** Fikiti starts it and waits. If it goes away mid-conversation, Fikiti says so and tries again on your next question.
- **An audio device disappears**, such as a USB microphone being unplugged: Fikiti notices within a couple of seconds and reconnects to whatever is there. If it can't, it keeps trying.
- **One turn fails:** in hands-free mode Fikiti logs it and keeps listening. Three failures in a row stop it, because something is properly broken.

Settings live in `config.yaml`, with an explanation next to each. Run `uv run pytest` for the tests.

## Licenses of the models

The models included in `src/fikiti/assets` are listed in its [NOTICE](src/fikiti/assets/NOTICE.md). Moonshine's English models are MIT. The Amy voice comes from [Mycroft's mimic3-voices](https://github.com/MycroftAI/mimic3-voices); see there for its terms. Llama 3.2 has [Meta's license](https://www.llama.com/llama3_2/license/).

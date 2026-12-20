# Fikiti

A voice assistant that runs entirely on your Mac: Whisper (speech to text), `llama3.2:1b` through Ollama, and Kokoro (text to speech).

**Status:** Phases 0–7 of the plan are done: setup, a terminal chat, spoken replies, push-to-talk, hands-free listening, a wake word, interrupting by voice, built-in skills, and timing logs with recovery from common failures. In hands-free mode Fikiti starts answering about 1.3–1.5 s after you stop talking.

## Setup

Requires an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), PortAudio (`brew install portaudio`) and [Ollama](https://ollama.com).

```bash
ollama pull llama3.2:1b
uv sync
uv run fikiti download-models   # Whisper small (~480 MB) + Kokoro (~355 MB), one time
uv run fikiti check             # verifies packages, Ollama, audio devices and a speech round trip
```

The first `check` after installing can take a few minutes while macOS scans the new native libraries. Later runs take a few seconds.

## Usage

```bash
uv run fikiti                      # talk or type to Fikiti, hear the replies; -v shows timings
uv run fikiti --mute               # replies as text only
uv run fikiti --no-mic             # type only, no voice input
uv run fikiti --hands-free         # no keys: just talk, and pause when you're done
uv run fikiti --wake               # like --hands-free, but sleeps until you say "hey Jarvis"
uv run fikiti --no-skills          # send everything to the model, even "what time is it?"
uv run fikiti say "Hello there."   # speak some text, handy for trying voices
uv run fikiti stats                # how long each stage of a turn takes, from the timing log
uv run fikiti menubar              # run from the menu bar instead of a terminal window (see below)
uv run fikiti ui                   # open Fikiti's page in your browser (see below)
```

**To talk:** press Enter on an empty line, speak, then press Enter again. Ctrl-C while listening cancels. To type instead, just type a message and press Enter. The microphone is only on while you're recording, and macOS shows its orange indicator during that time.

**Hands-free:** with `--hands-free`, Fikiti listens continuously and answers when you pause. Silero voice detection finds where your speech starts and ends; coughs and background noise are ignored. The microphone stays on for the whole session. Ctrl-C while Fikiti is listening quits. The thresholds are under `listen:` in `config.yaml`.

**Wake word:** with `--wake`, Fikiti ignores everything until it hears "hey Jarvis" (a short chime confirms it). You can say the question in the same breath ("Hey Jarvis, what time is it?") or after a pause. For 8 seconds after each answer it keeps listening, so follow-ups don't need the wake word; then it goes back to sleep. Saying "stop" or "never mind" ends a turn without asking the model. The wake phrase comes from openWakeWord's ready-made models (`hey_jarvis`, `alexa`, `hey_mycroft`, `hey_marvin`). A custom "hey Fikiti" would mean training a model with openWakeWord's training notebook and pointing `wake.model` at the `.onnx` file.

**Interrupting:** in both hands-free modes you can cut Fikiti off mid-answer. With headphones, just start talking. Through speakers the mic hears Fikiti, so only the wake word interrupts it there. `listen.interrupt: auto` picks between those from the output device's name; set it to `speech`, `wake_word` or `off` to choose yourself. Ctrl-C always stops an answer.

The first time, macOS asks whether your terminal app may use the microphone. If you said no, Fikiti will say the recording was complete silence; allow the terminal app under System Settings → Privacy & Security → Microphone, then restart it.

## Web page

`uv run fikiti ui` opens Fikiti in your browser, at `http://127.0.0.1:8765/`, listening hands-free.

- **The microphone:** a large microphone sits in the middle of the page. It turns into an ear while you're talking, shows a spinner while Fikiti thinks, and shows waves while Fikiti speaks. It dims while Fikiti waits for "hey Jarvis", and shows a crossed-out mic when paused.
- **The conversation:** everything Fikiti hears, and everything it says back, appears as chat bubbles below, along with timer alerts.
- **Theme:** the page follows your Mac's light or dark setting. The sun/moon button switches it, and your choice is remembered.
- **Controls:**
  - Click the microphone to pause or resume, or to stop Fikiti mid-answer.
  - The buttons at the top switch between the wake word, always listening, and paused.
  - **New conversation** clears the chat and Fikiti's memory of it.

Options: `--always` or `--paused` to start differently, `--port` to use another port, `--no-browser` to not open the page yourself, and `--demo` to play a scripted conversation with no models or microphone. The demo is handy for trying the page.

The microphone is used by Fikiti, not by the browser, so the browser never asks for permission. The page is served only on this computer's loopback address. Requests must carry that address as their host, and every request needs a random key that only the page Fikiti serves knows, so other websites can't control Fikiti through your browser. Ctrl-C in the terminal quits.

## Menu bar

`uv run fikiti menubar` runs Fikiti as a menu-bar app with no Dock icon, listening hands-free in the background. It starts waiting for "hey Jarvis". Add `--always` to start always listening, or `--paused` to start with the microphone off.

The icon shows what Fikiti is doing: 💤 asleep, 👂 listening, 🎙️ hearing you, 💭 thinking, 🗣️ speaking, ⏸️ paused, ⚠️ a problem (the menu says what). The menu also shows your last exchange. From the menu you can:

- switch between the wake word, always listening, and paused
- turn spoken replies off
- stop Fikiti mid-answer
- start a new conversation
- open the log folder
- quit

Paused closes the microphone completely, so macOS's orange microphone indicator goes off. Timers keep running, and still announce themselves, while paused.

The app runs for as long as the terminal that started it. To close the terminal and keep it running, start it with `nohup uv run fikiti menubar > /dev/null 2>&1 &`. Microphone permission belongs to the terminal app that started it.

## Skills

Some requests have to be answered correctly, and a 1B model can't be trusted with them: it makes up the time, gets arithmetic wrong, and claims to open apps or set timers it can't. Fikiti recognizes these with patterns and answers them directly. Everything else goes to the model.

| Skill | Try saying |
|---|---|
| Time and date | "What time is it?", "What's today's date?" |
| Timers and reminders | "Set a timer for 5 minutes", "Remind me in 20 minutes to check the oven", "How much time is left?", "Cancel the timer" |
| Maths | "What's 15 times 23?", "What's 12.5 percent of 80?", "What's the square root of 144?" |
| Apps | "Open Safari", "Launch VS Code", "Open settings" |
| Volume | "Turn it up", "Set the volume to 30 percent", "Mute" |
| Help | "What can you do?" |
| No internet | "What's the weather?", "Find a pizza place nearby": Fikiti says it can't look that up, instead of inventing an answer |

When a timer or reminder goes off, Fikiti plays a chime and says so, in any mode. In hands-free mode it ignores the microphone while announcing, so it doesn't answer itself. Skill answers are added to the conversation history like any other reply, so follow-ups work.

On a set of 32 requests (22 meant for skills, 10 general questions), the pattern matcher got 32 right in under 1 ms each. llama3.2:1b's own tool calling got 17 right at about 0.8 s each. It called `get_time` for every general question, and set "5 minutes" as 5 seconds. The test phrasings were written alongside the patterns, so treat the matcher's score as a best case.

## Logs and recovery

Fikiti writes warnings and errors to `~/Library/Logs/Fikiti/fikiti.log`, which you can also read in Console.app. It also records how long each stage of every turn took in `turns.jsonl`: transcription, first token, first audio and total. That log never records what was said. `uv run fikiti stats` summarizes it as median and 90th-percentile times for each way of talking (typed, push-to-talk, hands-free, wake). Set `log.turns: false` to stop recording timings.

When things go wrong:

- **Ollama isn't running:** at startup Fikiti starts the Ollama app in the background and waits for it, unless `llm.auto_start` is false or Ollama is on another machine. If Ollama goes away mid-conversation, Fikiti says "Sorry, I can't reach my language model right now" and tries again on your next question.
- **An audio device disappears**, such as AirPods disconnecting or a USB mic being unplugged: Fikiti notices within a couple of seconds and reconnects to whatever the current default devices are. If it can't, it drops the speech it was playing rather than hang, and keeps trying.
- **One turn fails**, for example a Whisper error: in hands-free mode Fikiti logs it, says what went wrong and keeps listening. Three failures in a row stop the session, because something is properly broken.

In the chat, `/reset` clears the conversation, `/quit` exits, and Ctrl-C stops a reply, including speech that's already playing. With `-v`, the timings for a spoken message are measured from when you pressed Enter to stop recording.

Replies are spoken while they are still being generated. The first chunk is kept short, so the first audio is ready quickly, and each later sentence is synthesized while the previous one plays. To change the voice, set `tts.voice` in `config.yaml`; the error for an unknown voice lists the available ones.

Settings (model, temperature, history length, voice, Whisper model) live in `config.yaml`. Run `uv run pytest` for the tests.

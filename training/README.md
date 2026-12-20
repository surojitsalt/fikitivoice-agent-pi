# How "hey Fikiti" was trained

You don't need any of this to use Fikiti: the trained model is already in `src/fikiti/assets/hey_fikiti.onnx`. It's here so the wake word can be improved, or changed to another phrase.

No voices were recorded. A bigger computer reads the phrase aloud thousands of times in different computer voices, along with phrases that sound like it and hours of made-up conversation, and a very small model learns to tell them apart. It sits on top of two ready-made speech models from [openWakeWord](https://github.com/dscripka/openWakeWord), which is why it can be so small.

## Training it again

This needs a Mac, for its built-in voices, with [Ollama](https://ollama.com) and `llama3.2:1b`, plus the Kokoro voice model that the [Mac version of Fikiti](https://github.com/surojitsalt/fikitivoiceagent) downloads. It can't be done on a Pi. From the project folder:

```bash
KOKORO=~/fikitivoiceagent/models         # the folder with kokoro-v1.0.onnx and voices-v1.0.bin
uv run --with kokoro-onnx,scipy,ollama python training/clips.py $KOKORO
for part in 0 1 2 3 4 5; do uv run --with scipy python training/features.py $part 6 & done; wait
uv run --with torch,onnx,onnxscript python training/train.py hey_fikiti.onnx
uv run --with kokoro-onnx,scipy,ollama python training/evaluate.py hey_fikiti.onnx $KOKORO
```

On an M1 Max, allow around two hours for the first step and one for the rest. The recordings go in `training/data`, which isn't committed.

To try the result, set `wake.model` in `config.yaml` to the path of the new file. Its name is the phrase: `hey_computer.onnx` becomes "hey computer". For a different phrase, change `HEY`, `FIKITI`, `MAC_SPELLINGS` and `SIMILAR` in `clips.py`, and `SIMILAR` in `evaluate.py`.

## How well it works

These are results on computer voices, phrases and conversation that training never used, at the default threshold of 0.7. The noise is as loud as it would be in a room with a fan or a running tap (10 dB below the voice), and then much louder (3 dB below).

| | "hey Fikiti" |
|---|---|
| Noticed in a quiet room | 124 of 124 |
| Noticed in a noisy room | 96% |
| Noticed in a very noisy room | 85% |
| Woken by mistake in 3.8 hours of nonstop conversation | twice |
| Woken by phrases chosen to sound like it | 37 of 240 |

openWakeWord's own "hey Jarvis" also woke twice on the same conversation. The similar phrases that still wake it are very close ones, such as "Hey, fake it easy" and "Hey, freaky tea".

Two cautions. No real person's voice was used in training or in this test, so expect it to do somewhat worse with real voices in real rooms. And half of this test was also used to choose between models; on the half that wasn't, the false wake-ups in conversation were the same, but similar phrases woke it more often (about 22% of the time, against 8%).

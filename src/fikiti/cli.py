"""Command-line entry point: `uv run fikiti [chat | say | check | download-models]`."""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import doctor
from .audio import MicStream, Recorder, output_device_name
from .config import Config, load_config
from .handsfree import HandsFree, resolve_interrupt
from .llm import ChatSession, LLMError, connect
from .logs import TurnLog, log, setup_logging, summarize
from .skills import Skills, default_skills
from .skills.timers import Timers
from .speech import Speaker, open_speaker
from .stt import WhisperSTT
from .text import SentenceChunker
from .ui import Announcer, ms, reply
from .vad import Listener, SileroVAD
from .wake import WakeWordDetector

COMMANDS_HELP = "/reset clears the conversation, /quit exits, Ctrl-C stops a reply."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fikiti", description="Fikiti, a local voice assistant.")
    parser.add_argument("-c", "--config", type=Path, help="path to config.yaml (default: ./config.yaml, else the project's own)")
    _add_chat_options(parser)
    sub = parser.add_subparsers(dest="command", metavar="command")
    _add_chat_options(sub.add_parser("chat", help="talk or type to Fikiti, replies spoken aloud (default)"), inherit=True)
    say = sub.add_parser("say", help="speak the given text (handy for trying voices)")
    say.add_argument("text", nargs="+", help="text to speak")
    sub.add_parser("check", help="verify packages, Ollama, audio devices and models")
    sub.add_parser("stats", help="how long each stage of a turn takes, from the timing log")
    ui = sub.add_parser("ui", help="open Fikiti's page in your browser: a microphone, and the conversation")
    ui_start = ui.add_mutually_exclusive_group()
    ui_start.add_argument("--always", action="store_true", help="start always listening, not waiting for the wake word")
    ui_start.add_argument("--paused", action="store_true", help="start paused, with the microphone off")
    ui.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default: 8765)")
    ui.add_argument("--no-browser", action="store_true", help="don't open the page automatically")
    ui.add_argument("--demo", action="store_true", help="play a scripted conversation: no models, no microphone")
    menubar = sub.add_parser("menubar", help="run Fikiti from the menu bar, listening in the background")
    start_in = menubar.add_mutually_exclusive_group()
    start_in.add_argument("--always", action="store_true", help="start always listening, not waiting for the wake word")
    start_in.add_argument("--paused", action="store_true", help="start paused, with the microphone off")
    sub.add_parser("download-models", help="download the Whisper and Kokoro model files")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
    except (OSError, ValueError, yaml.YAMLError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    try:
        if args.command == "check":
            return doctor.check(cfg)
        if args.command == "stats":
            print(summarize(cfg.log.dir / "turns.jsonl"))
            return 0
        if args.command == "ui":
            from . import webui

            return webui.run(cfg, mode="always" if args.always else "paused" if args.paused else "wake",
                             port=args.port, open_browser=not args.no_browser, demo=args.demo)
        if args.command == "menubar":
            from . import menubar_app  # loads AppKit, so only when asked for

            return menubar_app.run(cfg, mode="always" if args.always else "paused" if args.paused else "wake")
        if args.command == "download-models":
            return doctor.download_models(cfg)
        if args.command == "say":
            return run_say(cfg, " ".join(args.text))
        if (args.hands_free or args.wake) and args.no_mic:
            parser.error("--hands-free and --wake need the microphone, so they can't be combined with --no-mic")
        return run_chat(
            cfg,
            verbose=args.verbose,
            mute=args.mute,
            listen=not args.no_mic,
            hands_free=args.hands_free or args.wake,
            wake=args.wake,
            use_skills=not args.no_skills,
        )
    except KeyboardInterrupt:
        print(flush=True)
        return 130


def _add_chat_options(parser: argparse.ArgumentParser, inherit: bool = False) -> None:
    # On the subcommand, SUPPRESS keeps `fikiti -v chat` from being reset to False.
    default = argparse.SUPPRESS if inherit else False
    parser.add_argument("-v", "--verbose", action="store_true", default=default, help="show timings")
    parser.add_argument("--mute", action="store_true", default=default, help="don't speak replies")
    parser.add_argument("--no-mic", action="store_true", default=default, help="type only, no voice input")
    parser.add_argument(
        "--hands-free", action="store_true", default=default, help="listen continuously, no keys needed"
    )
    parser.add_argument(
        "--wake", action="store_true", default=default, help="hands-free, but sleep until the wake word"
    )
    parser.add_argument(
        "--no-skills", action="store_true", default=default,
        help="send everything to the model (no built-in time, timers, maths, apps, volume)",
    )


# ---------------------------------------------------------------- chat


@dataclass
class Mic:
    stt: WhisperSTT
    recorder: Recorder


def run_chat(
    cfg: Config,
    verbose: bool = False,
    mute: bool = False,
    listen: bool = True,
    hands_free: bool = False,
    wake: bool = False,
    use_skills: bool = True,
) -> int:
    try:
        import readline  # noqa: F401  (gives input() arrow keys and line history)
    except ImportError:
        pass

    log_file = setup_logging(cfg.log)
    log.info("starting: hands_free=%s wake=%s mute=%s listen=%s", hands_free, wake, mute, listen)
    if verbose and log_file:
        print(f"(log: {log_file})")
    turn_log = TurnLog.from_config(cfg.log)

    session = ChatSession(cfg.llm)
    started = _begin(f"Loading {cfg.llm.model}")
    try:
        if not connect(cfg.llm, session):
            return 1
    except LLMError as e:
        print(flush=True)
        print(f"error: {e}", file=sys.stderr)
        return 1
    _done(started, verbose)

    with ExitStack() as stack:
        speaker: Speaker | None = None
        if not mute:
            started = _begin(f"Loading voice {cfg.tts.voice}")
            try:
                speaker = stack.enter_context(open_speaker(cfg.tts))
                _done(started, verbose)
            except Exception as e:  # missing model files, unknown voice, no output device…
                print(flush=True)
                print(f"warning: speech is off ({e}). Replies will be text only.", file=sys.stderr)

        mic: Mic | None = None
        if listen:
            started = _begin(f"Loading Whisper {cfg.stt.model.rsplit('/', 1)[-1]}")
            try:
                stt = WhisperSTT(cfg.stt)
                stt.warm_up()
                mic = Mic(stt, Recorder(stt.sample_rate, cfg.stt.max_seconds))
                _done(started, verbose)
            except Exception as e:  # model not downloaded, MLX unavailable…
                print(flush=True)
                print(f"warning: voice input is off ({e}). Type your messages instead.", file=sys.stderr)

        announcer = Announcer(speaker, redraw_prompt=not hands_free)
        timers = Timers(announcer)
        stack.callback(timers.cancel_all)
        skills = default_skills(timers) if use_skills else None

        if not hands_free:
            return _chat_loop(session, speaker, mic, verbose, skills, turn_log)

        if mic is None:
            print("error: hands-free mode needs voice input, which isn't available.", file=sys.stderr)
            return 1
        return _run_hands_free(cfg, stack, session, speaker, mic.stt, wake, verbose, skills, announcer, turn_log)


def _run_hands_free(
    cfg: Config,
    stack: ExitStack,
    session: ChatSession,
    speaker: Speaker | None,
    stt: WhisperSTT,
    use_wake_word: bool,
    verbose: bool,
    skills: Skills | None,
    announcer: Announcer,
    turn_log: TurnLog,
) -> int:
    output = output_device_name()
    interrupt = resolve_interrupt(cfg.listen.interrupt, output, wake_available=True)
    if verbose and speaker is not None:
        print(f"(interrupt mode: {interrupt}, output device: {output or 'unknown'})")

    detector = None
    if use_wake_word or interrupt == "wake_word":
        started = _begin(f"Loading wake word {cfg.wake.model}")
        try:
            detector = WakeWordDetector(cfg.wake.model, cfg.wake.threshold)
            _done(started, verbose)
        except Exception as e:
            print(flush=True)
            if use_wake_word:
                print(f"error: {e}", file=sys.stderr)
                return 1
            print(f"warning: you won't be able to interrupt by voice ({e})", file=sys.stderr)

    started = _begin("Opening the microphone")
    try:
        stream = stack.enter_context(MicStream(stt.sample_rate))
        listener = Listener(cfg.listen, cfg.stt.max_seconds, stream, SileroVAD())
    except Exception as e:
        print(flush=True)
        print(f"error: can't listen hands-free ({e})", file=sys.stderr)
        return 1
    _done(started, verbose)

    return HandsFree(
        session, speaker, stt, listener, detector, cfg.wake,
        use_wake_word=use_wake_word,
        interrupt=interrupt,
        resume_delay=cfg.listen.resume_delay_ms / 1000,
        verbose=verbose,
        skills=skills,
        announcing=lambda: announcer.active,
        turn_log=turn_log,
    ).run()


def _chat_loop(
    session: ChatSession,
    speaker: Speaker | None,
    mic: Mic | None,
    verbose: bool,
    skills: Skills | None = None,
    turn_log: TurnLog | None = None,
) -> int:
    turn_log = turn_log or TurnLog(None)
    how = "Press Enter to talk (Enter again when done), or type a message." if mic else "Type a message."
    print(f"{how} {COMMANDS_HELP}\n")
    while True:
        try:
            text = input("you › ").strip()
        except (EOFError, KeyboardInterrupt):
            print(flush=True)
            return 0

        started = stt_seconds = audio_seconds = None
        mode = "typed"
        if not text:
            if mic is None:
                continue
            heard = _listen(mic, verbose)
            if heard is None:
                print(flush=True)
                continue
            text, started, stt_seconds, audio_seconds = heard
            mode = "push-to-talk"
        elif text in ("/quit", "/exit"):
            return 0
        elif text == "/reset":
            session.reset()
            print("(conversation cleared)\n")
            continue

        turn = reply(session, speaker, text, verbose, started=started, stt_seconds=stt_seconds, skills=skills)
        extra = {"audio_s": round(audio_seconds, 2)} if audio_seconds is not None else {}
        turn_log.write(mode=mode, **extra, **turn.record())
        print(flush=True)


def _listen(mic: Mic, verbose: bool) -> tuple[str, float, float, float] | None:
    """Record until Enter, then transcribe.

    Returns (text, when recording stopped, transcribe seconds, audio seconds), or None.
    """
    try:
        mic.recorder.start()
    except Exception as e:
        print(f"error: can't open the microphone ({e})", file=sys.stderr)
        return None
    print("  listening… press Enter when you're done", flush=True)
    try:
        input()
    except (EOFError, KeyboardInterrupt):
        mic.recorder.stop()
        print("  (cancelled)")
        return None

    stopped = time.perf_counter()
    audio = mic.recorder.stop()
    if mic.recorder.truncated:
        print(f"  (that was long, so only the first {mic.recorder.max_seconds:.0f} s were kept)")
    try:
        result = mic.stt.transcribe(audio)
    except Exception as e:  # a Whisper failure shouldn't end the chat
        log.exception("transcription failed")
        print(f"error: couldn't transcribe that ({type(e).__name__}: {e})", file=sys.stderr)
        return None
    stt_seconds = time.perf_counter() - stopped
    if not result.text:
        print(f"  {result.problem}")
        return None
    print(f"you said › {result.text}")
    audio_seconds = len(audio) / mic.stt.sample_rate
    if verbose:
        print(f"  ({audio_seconds:.1f} s of audio)")
    return result.text, stopped, stt_seconds, audio_seconds


# ---------------------------------------------------------------- say


def run_say(cfg: Config, text: str) -> int:
    try:
        with open_speaker(cfg.tts, warm_up=False) as speaker:
            chunker = SentenceChunker()
            for sentence in [*chunker.feed(text), chunker.flush()]:
                if sentence:
                    speaker.say(sentence)
            try:
                speaker.wait()
            except KeyboardInterrupt:
                speaker.stop()
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


# ---------------------------------------------------------------- helpers


def _begin(label: str) -> float:
    print(f"{label}…", end=" ", flush=True)
    return time.perf_counter()


def _done(started: float, verbose: bool) -> None:
    print(f"ready ({ms(time.perf_counter() - started)})." if verbose else "ready.")


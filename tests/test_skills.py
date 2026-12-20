import threading
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from fikiti.skills import SkillReply, Skills, default_skills, normalize
from fikiti.skills.apps import AppSkill
from fikiti.skills.clock import ClockSkill, ordinal
from fikiti.skills.info import HelpSkill, OfflineSkill
from fikiti.skills.maths import MathSkill, evaluate, parse, say_number
from fikiti.skills.numbers import words_to_numbers
from fikiti.skills.timers import Timers, TimerSkill, describe, parse_duration
from fikiti.skills.volume import VolumeSkill


def ask(skill, text):
    return skill.handle(normalize(text))


# ---------------------------------------------------------------- numbers and normalizing


@pytest.mark.parametrize(
    "words, digits",
    [
        ("five minutes", "5 minutes"), ("twenty five", "25"), ("one hundred and five", "105"),
        ("a hundred", "100"), ("two thousand three hundred", "2300"), ("one and a half hours", "1.5 hours"),
        ("5 and a half", "5.5"), ("a minute", "a minute"), ("and a half", "and a half"),
        ("ninety nine bottles", "99 bottles"),
    ],
)
def test_words_to_numbers(words, digits):
    assert words_to_numbers(words) == digits


@pytest.mark.parametrize(
    "said, command",
    [
        ("Could you set a timer for two minutes, please?", "set a timer for 2 minutes"),
        ("What's 1,250 times 4?", "what's 1250 times 4"),
        ("Hey, what time is it?", "what time is it"),
        ("What is twenty-five percent of 80?", "what is 25 percent of 80"),
        ("It costs 2.50.", "it costs 2.50"),  # decimal points survive, full stops don't
    ],
)
def test_normalize(said, command):
    assert normalize(said) == command


# ---------------------------------------------------------------- clock


@pytest.fixture
def clock():
    return ClockSkill(now=lambda: datetime(2026, 11, 22, 15, 42))


@pytest.mark.parametrize(
    "said, reply",
    [
        ("What time is it?", "It's 3:42 PM."),
        ("What's the time?", "It's 3:42 PM."),
        ("Tell me the time, please.", "It's 3:42 PM."),
        ("What time is it at the moment?", "It's 3:42 PM."),
        ("What's the time in Tokyo?", "I only know the time here: it's 3:42 PM."),
        ("What's today's date?", "Today is Sunday, November 22nd, 2026."),
        ("What day is it?", "Today is Sunday, November 22nd, 2026."),
        ("Is it time to go?", None),
        ("How much time is left on my timer?", None),  # that's the timer skill's
    ],
)
def test_clock(clock, said, reply):
    assert ask(clock, said) == reply


def test_ordinal():
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 31)] == [
        "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "23rd", "31st"]


# ---------------------------------------------------------------- maths


@pytest.mark.parametrize(
    "said, reply",
    [
        ("What is 15 times 23?", "15 times 23 is 345."),
        ("What's 15 x 23?", "15 times 23 is 345."),
        ("What's 12.5 percent of 80?", "12.5 percent of 80 is 10."),
        ("What is the square root of 144?", "The square root of 144 is 12."),
        ("What's 100 divided by 7?", "100 divided by 7 is about 14.29."),
        ("Two to the power of ten", "2 to the power of 10 is 1024."),
        ("What is 7 squared?", "7 squared is 49."),
        ("How much is 1,250 times four?", "1250 times 4 is 5000."),
        ("What's minus 3 plus 10?", "Minus 3 plus 10 is 7."),
        ("What is 2 plus 3 times 4?", "2 plus 3 times 4 is 14."),  # usual precedence
        ("What's 5 divided by 0?", "You can't divide by zero."),
        ("What is 2 to the power of 10000?", "That number is too big for me to work out."),
        ("What's the square root of minus 4?", "That doesn't have a real-number answer."),
        ("What is 5?", None),
        ("What is 5 plus?", None),
        ("What's the capital of France?", None),
        ("Set a timer for 5 minutes", None),
    ],
)
def test_maths(said, reply):
    assert ask(MathSkill(), said) == reply


def test_parse_returns_what_to_say_and_what_to_evaluate():
    assert parse("12.5 percent of 80") == ("12.5 percent of 80", "12.5 / 100 * 80")


@pytest.mark.parametrize("expression", ["__import__('os')", "open('x')", "(1).real", "[1, 2]", "x + 1"])
def test_evaluate_refuses_anything_but_arithmetic(expression):
    with pytest.raises(SyntaxError):
        evaluate(expression)


def test_say_number():
    assert [say_number(v) for v in (345, 10.0, 14.285714, 0.33333, 2.5)] == ["345", "10", "about 14.29", "about 0.333", "2.5"]


# ---------------------------------------------------------------- timers


class FakeTimers:
    def __init__(self):
        self.started, self.cancelled = [], 0
        self._now = 0.0

    def start(self, seconds, reminder=None):
        timer = SimpleNamespace(seconds=seconds, reminder=reminder, ends_at=self._now + seconds)
        self.started.append(timer)
        return timer

    def active(self):
        return list(self.started)

    def remaining(self, timer):
        return timer.ends_at - self._now

    def cancel_all(self):
        n, self.started = len(self.started), []
        return n


@pytest.mark.parametrize(
    "said, seconds",
    [
        ("set a timer for 5 minutes", 300), ("set a 10 minute timer", 600), ("timer for an hour and a half", 5400),
        ("set a timer for 1 hour and 30 minutes", 5400), ("timer for half an hour", 1800), ("30 sec timer", 30),
        ("set a timer for one and a half minutes", 90), ("a timer for a minute", 60),
    ],
)
def test_parse_duration(said, seconds):
    assert parse_duration(normalize(said)) == seconds


def test_set_a_timer():
    timers = FakeTimers()
    assert ask(TimerSkill(timers), "Set a timer for 5 minutes.") == "Timer set for 5 minutes."
    assert timers.started[0].seconds == 300


@pytest.mark.parametrize(
    "said, seconds, reminder",
    [
        ("Remind me in 10 minutes to call my mom.", 600, "call your mom"),
        ("Remind me to check the oven in 20 minutes", 1200, "check the oven"),
        ("Remind me in an hour", 3600, ""),  # a reminder with nothing to remind about
    ],
)
def test_reminders(said, seconds, reminder):
    timers = FakeTimers()
    reply = ask(TimerSkill(timers), said)
    assert (timers.started[0].seconds, timers.started[0].reminder) == (seconds, reminder)
    assert reply.startswith("Okay, I'll remind you in")


def test_reminder_without_a_time_asks_when():
    assert "When should I remind you" in ask(TimerSkill(FakeTimers()), "Remind me to call mom")


def test_asks_how_long_then_takes_a_bare_duration():
    timers = FakeTimers()
    skill = TimerSkill(timers)
    assert ask(skill, "Set a timer") == "How long should the timer be?"
    assert ask(skill, "Five minutes") == "Timer set for 5 minutes."
    assert ask(skill, "Ten minutes") is None  # only right after the question


def test_timer_status_and_cancel():
    timers = FakeTimers()
    skill = TimerSkill(timers)
    assert ask(skill, "How much time is left on my timer?") == "You don't have any timers running."
    ask(skill, "Set a timer for 5 minutes")
    timers._now = 72
    assert ask(skill, "How much time is left on my timer?") == "3 minutes and 48 seconds left on your timer for 5 minutes."
    assert ask(skill, "Cancel the timer") == "Cancelled your timer."
    assert ask(skill, "Cancel the timer") == "You don't have any timers running."


def test_timer_limits_and_non_timer_questions():
    skill = TimerSkill(FakeTimers())
    assert ask(skill, "Set a timer for 48 hours") == "I can only set timers for up to 24 hours."
    assert ask(skill, "What's a good timer app?") is None


def test_describe():
    assert [describe(s) for s in (1, 45, 60, 90, 3600, 5400, 3725)] == [
        "1 second", "45 seconds", "1 minute", "1 minute and 30 seconds", "1 hour", "1 hour and 30 minutes",
        "1 hour, 2 minutes and 5 seconds"]


def test_real_timers_go_off_and_can_be_cancelled():
    messages, done = [], threading.Event()
    timers = Timers(lambda m: (messages.append(m), done.set()))
    timers.start(0.05)
    cancelled = timers.start(0.05, reminder="never")
    timers._timers.remove(cancelled)  # as if cancelled just as it fired
    assert done.wait(2)
    assert messages == ["Time's up! Your timer for 1 second is done."]
    timers.start(10)
    assert timers.cancel_all() == 1 and timers.active() == []


# ---------------------------------------------------------------- apps


@pytest.fixture
def apps(tmp_path):
    for name in ("Safari", "Google Chrome", "Visual Studio Code", "System Settings", "Weather"):
        (tmp_path / f"{name}.app").mkdir()
    (tmp_path / "Adobe Acrobat DC").mkdir()
    (tmp_path / "Adobe Acrobat DC" / "Adobe Acrobat.app").mkdir()
    ran = []
    skill = AppSkill(app_dirs=[tmp_path, tmp_path / "missing"],
                     run=lambda cmd, **kw: (ran.append(cmd), SimpleNamespace(returncode=0))[1])
    return skill, ran


@pytest.mark.parametrize(
    "said, app",
    [
        ("Open Safari.", "Safari"), ("Could you open Chrome please?", "Google Chrome"), ("Launch VS Code", "Visual Studio Code"),
        ("Open settings", "System Settings"), ("Open safary", "Safari"), ("Open the Weather app", "Weather"),
        ("Open Acrobat", "Adobe Acrobat"),
    ],
)
def test_open_apps(apps, said, app):
    skill, ran = apps
    assert ask(skill, said) == f"Opening {app}."
    assert Path(ran[0][1]).stem == app and ran[0][0] == "open"


def test_unknown_apps(apps):
    skill, ran = apps
    assert ask(skill, "Open Spotify") == "I couldn't find an app called spotify."
    assert ask(skill, "Run a mile") is None  # not about apps at all
    assert ran == []


def test_app_that_fails_to_open(tmp_path):
    (tmp_path / "Safari.app").mkdir()
    skill = AppSkill(app_dirs=[tmp_path], run=lambda cmd, **kw: SimpleNamespace(returncode=1))
    assert ask(skill, "open safari") == "Sorry, I couldn't open Safari."


# ---------------------------------------------------------------- volume


@pytest.fixture
def volume():
    state = {"level": 40, "scripts": []}

    def run(cmd, **kw):
        script = cmd[2]
        state["scripts"].append(script)
        if script.startswith("set volume output volume"):
            state["level"] = int(script.split()[4])
        return SimpleNamespace(returncode=0, stdout=str(state["level"]), stderr="")

    return VolumeSkill(run=run), state


@pytest.mark.parametrize(
    "said, reply, level",
    [
        ("Turn it up", "Volume up to 50 percent.", 50),
        ("Make it quieter", "Volume down to 30 percent.", 30),
        ("Set the volume to 25%", "Volume set to 25 percent.", 25),
        ("Volume 150", "Volume set to 100 percent.", 100),
        ("What's the volume?", "The volume is at 40 percent.", 40),
    ],
)
def test_volume(volume, said, reply, level):
    skill, state = volume
    assert ask(skill, said) == reply
    assert state["level"] == level


def test_mute_happens_after_saying_so(volume):
    skill, state = volume
    reply = ask(skill, "Mute")
    assert isinstance(reply, SkillReply) and reply.text == "Muting."
    assert state["scripts"] == []  # not muted yet: the confirmation would be silent
    reply.then()
    assert state["scripts"] == ["set volume with output muted"]


def test_volume_at_the_limits(volume):
    skill, state = volume
    state["level"] = 100
    assert ask(skill, "louder") == "The volume is already at maximum."


# ---------------------------------------------------------------- help and offline


@pytest.mark.parametrize(
    "said, blocked",
    [
        ("What's the weather like tomorrow?", True), ("Find me a pizza place nearby", True),
        ("What's the latest news?", True), ("Look it up", True), ("What's the stock price of Apple?", True),
        ("Who founded Google?", False), ("What's the closest planet to the sun?", False),
        ("What is an exchange rate?", False), ("Tell me about the history of Paris", False),
    ],
)
def test_offline_requests_get_an_honest_answer(said, blocked):
    reply = ask(OfflineSkill(), said)
    assert (reply is not None and "internet access" in reply) is blocked


def test_help():
    assert "timers" in ask(HelpSkill(), "What can you do?")
    assert ask(HelpSkill(), "What can you tell me about Rome?") is None


# ---------------------------------------------------------------- the router


def test_router_order_and_fallthrough(tmp_path):
    skills = default_skills(FakeTimers())
    apps = next(s for s in skills.skills if s.name == "apps")
    apps.app_dirs = [tmp_path]
    (tmp_path / "Weather.app").mkdir()
    apps.run = lambda cmd, **kw: SimpleNamespace(returncode=0)

    assert skills.handle("Start a timer for 2 minutes")[0] == "timer"  # not an app called "a timer"
    assert skills.handle("Open Weather")[0] == "apps"  # the app, not "no internet"
    assert skills.handle("What's the weather?")[0] == "offline"
    assert skills.handle("Tell me a joke") is None  # goes to the model


def test_router_turns_errors_into_a_reply():
    class Broken:
        name = "broken"

        def handle(self, command):
            raise RuntimeError("no output device")

    name, reply = Skills([Broken()]).handle("anything")
    assert name == "broken" and reply.text == "Sorry, that didn't work: no output device"

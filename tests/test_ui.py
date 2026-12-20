from fikiti.skills import SkillReply
from fikiti.ui import Announcer, reply


class FakeSession:
    def __init__(self):
        self.asked, self.exchanges = [], []

    def stream_reply(self, text):
        self.asked.append(text)
        yield "From the model."

    def add_exchange(self, user, assistant):
        self.exchanges.append((user, assistant))


class FakeSkills:
    def __init__(self, result=None):
        self.result = result

    def handle(self, text):
        return self.result


class FakeSpeaker:
    sample_rate = 24_000
    first_sound_at = None

    def __init__(self):
        self.said, self.sounds, self.busy = [], 0, False

    def start_turn(self):
        pass

    def say(self, text):
        self.said.append(text)
        self.busy = True

    def wait(self):
        self.busy = False

    def play_sound(self, samples):
        self.sounds += 1


def test_skill_answers_skip_the_model_but_join_the_history(capsys):
    done = []
    session, speaker = FakeSession(), FakeSpeaker()
    skills = FakeSkills(("volume", SkillReply("Muting.", then=lambda: done.append(speaker.said[:]))))
    reply(session, speaker, "Mute", verbose=True, skills=skills)
    assert session.asked == []
    assert session.exchanges == [("Mute", "Muting.")]
    assert done == [["Muting."]]  # the action ran after the reply was spoken
    out = capsys.readouterr().out
    assert "fikiti › Muting." in out and "(volume skill" in out


def test_everything_else_goes_to_the_model():
    session = FakeSession()
    reply(session, None, "Tell me a joke", verbose=False, skills=FakeSkills(None))
    assert session.asked == ["Tell me a joke"] and session.exchanges == []


def test_a_failing_after_action_is_reported_not_raised(capsys):
    def boom():
        raise RuntimeError("the display went away")

    reply(FakeSession(), None, "Mute", verbose=False, skills=FakeSkills(("volume", SkillReply("Muting.", then=boom))))
    assert "the display went away" in capsys.readouterr().err


def test_announcer_speaks_and_is_active_until_done(capsys):
    speaker = FakeSpeaker()
    announce = Announcer(speaker)
    assert not announce.active
    announce("Time's up!")
    assert speaker.said == ["Time's up!"] and speaker.sounds == 1
    assert announce.active
    speaker.wait()
    assert not announce.active
    assert "[timer] Time's up!" in capsys.readouterr().out


def test_announcer_without_speech_rings_the_bell(capsys):
    announce = Announcer(None)
    announce("Reminder: stretch.")
    out = capsys.readouterr().out
    assert "[timer] Reminder: stretch." in out and "\a" in out
    assert not announce.active


def test_reply_text_is_kept_but_never_logged():
    turn = reply(FakeSession(), None, "Tell me a joke", verbose=False)
    assert turn.reply_text == "From the model."
    assert "reply_text" not in turn.record()


def test_announcer_tells_the_page_too():
    alerts = []
    Announcer(None, on_alert=alerts.append)("Reminder: stretch.")
    assert alerts == ["Reminder: stretch."]

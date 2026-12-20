from types import SimpleNamespace

import httpx
import ollama
import pytest

from fikiti.config import LLMConfig
from fikiti.llm import ChatSession, LLMError, ModelNotFound, OllamaUnavailable


def chunk(text: str):
    return SimpleNamespace(message=SimpleNamespace(content=text))


class FakeStream:
    def __init__(self, parts, fail_after=None):
        self.parts = parts
        self.fail_after = fail_after
        self.closed = False

    def __iter__(self):
        for i, p in enumerate(self.parts):
            if self.fail_after is not None and i == self.fail_after:
                raise httpx.ReadError("connection dropped")
            yield chunk(p)

    def close(self):
        self.closed = True


class FakeClient:
    def __init__(self, replies=(), show_error=None, fail_after=None):
        self.replies = list(replies)
        self.show_error = show_error
        self.fail_after = fail_after
        self.calls = []
        self.streams = []

    def show(self, model):
        if self.show_error:
            raise self.show_error

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if not kwargs.get("stream"):
            return None
        stream = FakeStream(self.replies.pop(0), self.fail_after)
        self.streams.append(stream)
        return stream


def make_session(client, **cfg):
    return ChatSession(LLMConfig(**cfg), client=client)


def test_streams_chunks_and_records_turn():
    client = FakeClient(replies=[["Hi", " there", "!"]])
    session = make_session(client, system_prompt="be brief", temperature=0.3, num_ctx=2048)

    assert list(session.stream_reply("hello")) == ["Hi", " there", "!"]
    assert session.history == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "Hi there!"},
    ]
    call = client.calls[0]
    assert call["messages"][0] == {"role": "system", "content": "be brief"}
    assert call["messages"][-1] == {"role": "user", "content": "hello"}
    assert call["options"] == {"temperature": 0.3, "num_ctx": 2048}
    assert client.streams[0].closed


def test_a_full_history_loses_half_its_turns_at_once():
    client = FakeClient(replies=[[f"answer {i}"] for i in range(7)])
    session = make_session(client, max_history_turns=4)

    sizes = []
    for i in range(7):
        list(session.stream_reply(f"question {i}"))
        sizes.append(len(session.history) // 2)

    assert sizes == [1, 2, 3, 4, 2, 3, 4]  # so most questions leave the start of the prompt as it was
    assert [m["content"] for m in session.history[:2]] == ["question 3", "answer 3"]  # whole turns, newest kept


def test_no_history_at_all():
    session = make_session(FakeClient(replies=[["ok"]]), max_history_turns=0)
    list(session.stream_reply("hi"))
    assert session.history == []


def test_interrupted_reply_keeps_partial_text_and_closes_stream():
    client = FakeClient(replies=[["The answer", " is", " long"]])
    session = make_session(client)

    reply = session.stream_reply("tell me")
    assert next(reply) == "The answer"
    reply.close()

    assert session.history[-1] == {"role": "assistant", "content": "The answer"}
    assert client.streams[0].closed


def test_empty_reply_drops_the_question():
    client = FakeClient(replies=[["", "  "]])
    session = make_session(client)

    assert list(session.stream_reply("hello?")) == ["  "]
    assert session.history == []


def test_connection_lost_mid_stream_is_reported_and_partial_kept():
    client = FakeClient(replies=[["Partial", " answer"]], fail_after=1)
    session = make_session(client)

    reply = session.stream_reply("hi")
    assert next(reply) == "Partial"
    with pytest.raises(OllamaUnavailable):
        next(reply)
    assert session.history[-1] == {"role": "assistant", "content": "Partial"}


def test_reset_clears_history():
    session = make_session(FakeClient(replies=[["ok"]]))
    list(session.stream_reply("hi"))
    session.reset()
    assert session.messages() == [{"role": "system", "content": session.cfg.system_prompt}]


@pytest.mark.parametrize(
    "error, expected",
    [
        (ConnectionError("refused"), OllamaUnavailable),
        (ollama.ResponseError("model not found", 404), ModelNotFound),
        (ollama.ResponseError("boom", 500), LLMError),
    ],
)
def test_ensure_ready_translates_errors(error, expected):
    session = make_session(FakeClient(show_error=error))
    with pytest.raises(expected):
        session.ensure_ready()


def test_ensure_ready_reads_the_system_prompt_ahead_of_the_first_question():
    client = FakeClient(replies=[["hello"]])
    session = make_session(client, keep_alive="5m")
    session.ensure_ready()
    warm_up = client.calls[0]
    assert [m["role"] for m in warm_up["messages"]] == ["system"]
    assert warm_up["options"]["num_predict"] == 1 and warm_up["keep_alive"] == "5m"
    list(session.stream_reply("hi"))
    assert client.calls[1]["options"]["num_ctx"] == warm_up["options"]["num_ctx"]  # else Ollama reloads the model

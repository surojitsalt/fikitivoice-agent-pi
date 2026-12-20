import pytest

from fikiti.text import SentenceChunker, clean_for_speech


def split(text: str, step: int = 1, **kw) -> list[str]:
    """Feed `text` in small pieces like a token stream, then flush."""
    chunker = SentenceChunker(**kw)
    out = []
    for i in range(0, len(text), step):
        out += chunker.feed(text[i : i + step])
    if rest := chunker.flush():
        out.append(rest)
    return out


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Hello there. How are you? I'm fine!", ["Hello there.", "How are you?", "I'm fine!"]),
        ("Paris has 2.1 million people. Nice.", ["Paris has 2.1 million people.", "Nice."]),
        ("Dr. Smith lives on Main St. in town. Yes.", ["Dr. Smith lives on Main St. in town.", "Yes."]),
        ("Try fruit, e.g. apples. Okay.", ["Try fruit, e.g. apples.", "Okay."]),
        ("J. K. Rowling wrote it. Yes.", ["J. K. Rowling wrote it.", "Yes."]),
        ("So do I. Great.", ["So do I.", "Great."]),
        ("The answer is no. Okay.", ["The answer is no.", "Okay."]),
        ('He said "stop." Then he left.', ['He said "stop."', "Then he left."]),
        ("Well... maybe.", ["Well...", "maybe."]),
        ("Steps:\n1. Open it.\n2. Close it.", ["Steps:", "1. Open it.", "2. Close it."]),
        ("Two things:\n- apples\n- pears", ["Two things:", "- apples.", "- pears"]),
        ("No punctuation at all", ["No punctuation at all"]),
        ("", []),
    ],
)
def test_sentence_splitting(text, expected):
    assert split(text) == expected
    assert split(text, step=7) == expected


def test_sentence_is_released_as_soon_as_next_word_starts():
    chunker = SentenceChunker()
    assert chunker.feed("Hi there.") == []  # could still be "there.com" or "2.5"
    assert chunker.feed(" How") == ["Hi there."]


def test_first_chunk_is_cut_early_so_speech_starts_fast():
    assert split("I'm Fikiti, a friendly voice assistant running on your computer. Hi.") == [
        "I'm Fikiti,",
        "a friendly voice assistant running on your computer.",
        "Hi.",
    ]
    text = "A rainbow forms when sunlight passes through water droplets in the air. Pretty."
    parts = split(text)
    assert parts[0] == "A rainbow forms when sunlight passes"  # no comma: cut at a word
    assert parts[1:] == ["through water droplets in the air.", "Pretty."]


def test_short_first_sentence_is_not_cut():
    assert split("Sure, here you go. Next.") == ["Sure, here you go.", "Next."]


def test_run_on_sentence_is_cut_at_a_comma():
    text = "This sentence keeps going, " + "and on " * 10 + "and finally ends."
    parts = split(text, step=3, max_chars=60)
    assert all(len(p) <= 60 for p in parts)
    assert parts[0] == "This sentence keeps going,"
    assert " ".join(parts) == text


@pytest.mark.parametrize(
    "raw, spoken",
    [
        ("**Bold** and *italic* and `code`", "Bold and italic and code"),
        ("__Also bold__ and _also italic_ and ~~gone~~", "Also bold and also italic and gone"),
        ("- item one", "item one"),
        ("2) second item", "second item"),
        ("## Heading", "Heading"),
        ("> quoted", "quoted"),
        ("See [the docs](https://x.example/a) or https://example.com now.", "See the docs or now."),
        ("Great job! 🎉👍", "Great job!"),
        ("Sunny ☀️ today", "Sunny today"),
        ("Use snake_case_names here", "Use snake_case_names here"),
        ("Code:\n```python\nprint(1)\n```\nDone.", "Code: Done."),
        ("  lots   of\n\nspace  ", "lots of space"),
        ("🙂", ""),
    ],
)
def test_clean_for_speech(raw, spoken):
    assert clean_for_speech(raw) == spoken

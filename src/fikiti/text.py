"""Turn the model's streamed text into clean, speakable sentences."""

from __future__ import annotations

import re

# Sentence-ending punctuation (plus any closing quotes/brackets) followed by
# whitespace, or a line break. Requiring the whitespace means "2.1" or "e.g."
# mid-stream are never split before we've seen what comes next.
_BOUNDARY = re.compile(r"""[.!?…]+["'”’)\]]*(?=\s)|\n+""")
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "vs", "etc", "approx",
    "fig", "inc", "ltd", "dept", "jan", "feb", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec",
}
_SOFT_BREAKS = (", ", "; ", ": ", " - ", " – ", " — ")
_LINE_END_PUNCTUATION = ".!?…:;,"


class SentenceChunker:
    """Collects streamed text and hands back speakable chunks as soon as they end.

    Chunks are normally whole sentences. Two exceptions keep speech responsive,
    since synthesis time grows with chunk length:
    - The first chunk of a reply is cut at a comma (or a space) once it passes
      `first_max_chars`, so the first audio is ready quickly.
    - Run-on sentences are cut the same way once they pass `max_chars`.

    Lines that end without punctuation (list items) get a period so they are
    spoken, and paused after, like sentences.
    """

    def __init__(self, max_chars: int = 220, first_max_chars: int = 40) -> None:
        self.max_chars = max_chars
        self.first_max_chars = first_max_chars
        self._buf = ""
        self._emitted = False

    def feed(self, text: str) -> list[str]:
        self._buf += text
        chunks: list[str] = []
        start = 0
        for m in _BOUNDARY.finditer(self._buf):
            if m.group().startswith(".") and _is_false_stop(self._buf, start, m.start()):
                continue
            if sentence := self._buf[start : m.end()].strip():
                if m.group().startswith("\n") and sentence[-1] not in _LINE_END_PUNCTUATION:
                    sentence += "."
                chunks.append(sentence)
            start = m.end()
        self._buf = self._buf[start:]

        while True:
            first = not (self._emitted or chunks)
            limit = self.first_max_chars if first else self.max_chars
            if len(self._buf) <= limit:
                break
            cut = _soft_break(self._buf, limit, min_len=8 if first else limit // 3)
            if piece := self._buf[:cut].strip():
                chunks.append(piece)
            self._buf = self._buf[cut:]

        self._emitted = self._emitted or bool(chunks)
        return chunks

    def flush(self) -> str | None:
        rest, self._buf = self._buf.strip(), ""
        return rest or None


def _is_false_stop(buf: str, start: int, dot: int) -> bool:
    """True if the '.' at `dot` ends an abbreviation, an initial, or a list number."""
    m = re.search(r"(\S+)$", buf[start:dot])
    if not m:
        return False
    word = m.group(1).lstrip("([\"'“‘")
    if word.lower() in _ABBREVIATIONS or "." in word:  # "Dr.", "e.g.", "U.S."
        return True
    if len(word) == 1 and word.isupper() and word != "I":  # "J. K. Rowling", not "so do I."
        return True
    word_start = start + m.start(1)
    line_start = buf.rfind("\n", 0, word_start) + 1
    return word.isdigit() and not buf[line_start:word_start].strip()  # "1. First step"


def _soft_break(buf: str, limit: int, min_len: int) -> int:
    """Where to cut an over-long chunk: after the last clause break, else the last space."""
    for sep in _SOFT_BREAKS:
        i = buf.rfind(sep, 0, limit)
        if i >= min_len:
            return i + len(sep)
    i = buf.rfind(" ", 0, limit)
    return i + 1 if i > 0 else limit


# ---------------------------------------------------------------- cleaning

_CLEANUPS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"```.*?(```|$)", re.S), " "),                 # fenced code
    (re.compile(r"`([^`]*)`"), r"\1"),                          # inline code
    (re.compile(r"!?\[([^\]]*)\]\([^)]*\)"), r"\1"),            # [text](url)
    (re.compile(r"<?https?://\S+>?"), ""),                      # bare URLs
    (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""),               # headings
    (re.compile(r"^\s*>\s?", re.M), ""),                        # block quotes
    (re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.M), ""),       # list markers
    (re.compile(r"(\*\*|__|~~)(.+?)\1"), r"\2"),                # **bold**, __bold__, ~~strike~~
    (re.compile(r"(?<!\w)[*_](?=\S)(.+?)(?<=\S)[*_](?!\w)"), r"\1"),  # *italic*, _italic_
    (re.compile(r"\*+"), ""),                                   # stray asterisks
    (re.compile(                                                # emoji and pictographs
        "[\U0001F000-\U0001FAFF\U00002600-\U000027BF️‍]"
    ), ""),
    (re.compile(r"\s+"), " "),
]


def clean_for_speech(text: str) -> str:
    """Strip markdown, links and emoji the model might emit despite being told not to."""
    for pattern, repl in _CLEANUPS:
        text = pattern.sub(repl, text)
    return text.strip()

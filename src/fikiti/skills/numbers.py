"""Spoken numbers to digits: "twenty five" → 25, "one and a half" → 1.5.

Speech recognition usually writes numbers as digits, but small ones often come out as
words ("two minutes", "a hundred"), so skills normalize them first.
"""

from __future__ import annotations

import re

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SCALES = {"thousand": 1_000, "million": 1_000_000}
_DIGITS = re.compile(r"\d+(?:\.\d+)?$")


def words_to_numbers(text: str) -> str:
    """Replace spelled-out numbers in lowercase, space-separated text with digits."""
    words = text.split()
    out: list[str] = []
    i = 0
    while i < len(words):
        value, end = _parse(words, i)
        if value is not None and end == i + 1 and _DIGITS.match(words[i]):
            out.append(words[i])  # already digits: keep "2.50" as written
            i = end
        elif value is None:
            out.append(words[i])
            i += 1
        else:
            out.append(format_number(value))
            i = end
    return " ".join(out)


def format_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _parse(words: list[str], i: int) -> tuple[float | None, int]:
    if _DIGITS.match(words[i]):
        return _and_a_half(words, i + 1, float(words[i]))

    total = current = 0
    seen = after_scale = False
    j = i
    while j < len(words):
        w = words[j]
        nxt = words[j + 1] if j + 1 < len(words) else ""
        if w in _UNITS:
            current += _UNITS[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w in ("a", "an") and not seen and nxt in ("hundred", *_SCALES):
            current = 1  # "a hundred", "a thousand"
        elif w == "hundred" and (seen or current):
            current *= 100
            after_scale = True
        elif w in _SCALES and (seen or current):
            total += current * _SCALES[w]
            current = 0
            after_scale = True
        elif w == "and" and after_scale and (nxt in _UNITS or nxt in _TENS):
            pass  # "one hundred and five"
        else:
            break
        if w not in ("a", "an", "and"):
            seen = True
        j += 1
    if not seen:
        return None, i
    return _and_a_half(words, j, float(total + current))


def _and_a_half(words: list[str], j: int, value: float) -> tuple[float, int]:
    if words[j : j + 3] == ["and", "a", "half"]:
        return value + 0.5, j + 3
    return value, j

"""Spoken arithmetic, evaluated exactly (the 1B model gets sums wrong)."""

from __future__ import annotations

import ast
import math
import re

from .numbers import format_number

# Anything people put in front of a sum. This can be generous, because what's left has to be a sum and nothing else.
_PREAMBLE = re.compile(
    r"^(?:(?:what(?:'s| is| does)?|whats|how much (?:is|are)|calculate|compute|work out|figure out|solve"
    r"|(?:do |if |whether )?you (?:know|can tell me)|tell me|let me know|if|whether"
    r"|i(?:'m| am| was)? ask(?:ing|ed)(?: you)?|i (?:just )?want(?:ed)? to know|i(?:'d| would) like to know"
    r"|the answer (?:to|of)|the result of|the sum of|no|well|and|then|now)\s+)+"
)
_TRAILER = re.compile(r"\s+(?:equals?|makes?|comes? to|is)$")

# Spoken operator → (Python, how to say it back). Tried in this order.
_OPS = [
    (r"(?:the )?square root of|√", "sqrt", "the square root of"),
    (r"(?:raised )?to the power of|raised to|\*\*|\^", "**", "to the power of"),
    (r"squared", "** 2", "squared"),
    (r"cubed", "** 3", "cubed"),
    (r"percent of|% of", "/ 100 *", "percent of"),
    (r"percent|%", "/ 100", "percent"),
    (r"multiplied by|times|\*", "*", "times"),
    (r"divided by|over|÷|/", "/", "divided by"),
    (r"plus|\+", "+", "plus"),
    (r"minus|−|-", "-", "minus"),
    (r"modulo|mod", "%", "modulo"),
]
_TOKEN = re.compile(
    "|".join([r"(?P<num>\d+(?:\.\d+)?)", r"(?P<lp>\()", r"(?P<rp>\))", r"(?P<ws>\s+)",
              *(f"(?P<op{i}>{pattern})" for i, (pattern, _, _) in enumerate(_OPS))])
)


class MathSkill:
    name = "maths"

    def handle(self, command: str) -> str | None:
        parsed = parse(command)
        if parsed is None:
            return None
        spoken, expression = parsed
        try:
            value = evaluate(expression)
        except SyntaxError:
            return None  # "5 plus" — not a complete sum, so not for us
        except ZeroDivisionError:
            return "You can't divide by zero."
        except OverflowError:
            return "That number is too big for me to work out."
        except ValueError:
            return "That doesn't have a real-number answer."
        return f"{spoken[0].upper()}{spoken[1:]} is {say_number(value)}."


def parse(command: str) -> tuple[str, str] | None:
    """ "what's 12.5 percent of 80" → ("12.5 percent of 80", "12.5 / 100 * 80"), or None if it isn't a sum."""
    t = _TRAILER.sub("", _PREAMBLE.sub("", command)).strip()
    t = re.sub(r"(?<=\d)\s*[x×]\s*(?=\d)", " times ", t)  # "15 x 23"
    python, spoken = [], []
    numbers = operators = 0
    pos = 0
    while pos < len(t):
        m = _TOKEN.match(t, pos)
        if not m:
            return None  # a word that isn't part of a sum
        pos = m.end()
        kind = m.lastgroup
        if kind == "ws":
            continue
        if kind == "num":
            numbers += 1
            python.append(m.group())
            spoken.append(m.group())
        elif kind in ("lp", "rp"):
            python.append(m.group())
        else:
            _, py, say = _OPS[int(kind[2:])]
            operators += 1
            python.append(py)
            spoken.append(say)
    if not numbers or not operators:
        return None
    expression = re.sub(r"sqrt\s+(-?\s*\d+(?:\.\d+)?)", r"sqrt(\1)", " ".join(python))
    return " ".join(spoken), expression


def evaluate(expression: str) -> float:
    """Evaluate +, -, *, /, %, ** and sqrt() only. Never uses eval()."""
    return _eval(ast.parse(expression, mode="eval").body)


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Add):
            return a + b
        if isinstance(node.op, ast.Sub):
            return a - b
        if isinstance(node.op, ast.Mult):
            return a * b
        if isinstance(node.op, ast.Div):
            return a / b
        if isinstance(node.op, ast.Mod):
            return a % b
        if isinstance(node.op, ast.Pow):
            if abs(b) > 1000 or (abs(a) > 1 and b * math.log10(abs(a)) > 100):
                raise OverflowError("result too large")
            result = a ** b
            if isinstance(result, complex):
                raise ValueError("complex result")
            return result
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt"
            and len(node.args) == 1 and not node.keywords):
        return math.sqrt(_eval(node.args[0]))  # ValueError for negatives
    raise SyntaxError("not a sum")


def say_number(value: float) -> str:
    """345 → "345", 14.2857… → "about 14.29"."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        value = int(value)
    if isinstance(value, int):
        return str(value)
    rounded = round(value, 2) if abs(value) >= 1 else float(f"{value:.3g}")
    return ("about " if rounded != value else "") + format_number(rounded)

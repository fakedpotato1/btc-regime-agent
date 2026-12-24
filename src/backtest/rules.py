"""The strategy rule language: parse, validate and evaluate rule expressions.

A rule is a text formula such as "rsi(close, 14) < 30 and close > ema(close, 200)".
It is parsed with Python's `ast` module and checked against a whitelist BEFORE
anything runs. Nothing is ever passed to eval(): the checked tree is walked by
our own evaluator, which can only call the indicator functions listed below.

Safety by construction:
  * no imports, attribute access, subscripts, lambdas or unknown names;
  * every indicator looks only backwards and prev() requires k >= 1,
    so a rule cannot use future data.
"""
import ast
import operator
from dataclasses import dataclass

import pandas as pd

from . import indicators as ind

MAX_RULE_LENGTH = 500
MAX_PERIOD = 1000

PRICE_NAMES = ("open", "high", "low", "close", "volume")
BOOL_NAMES = {"true": True, "false": False}

# name -> (argument kinds, return type). "series" = any numeric expression; "int" = a literal period;
# "fraction" = a literal number strictly between 0 and 1.
FUNCTIONS = {
    "ema":           (("series", "int"), "num"),
    "sma":           (("series", "int"), "num"),
    "rsi":           (("series", "int"), "num"),
    "atr":           (("int",), "num"),
    "true_range":    ((), "num"),
    "highest":       (("series", "int"), "num"),
    "lowest":        (("series", "int"), "num"),
    "quantile":      (("series", "int", "fraction"), "num"),
    "larger":        (("series", "series"), "num"),
    "smaller":       (("series", "series"), "num"),
    "prev":          (("series", "int"), "num"),
    "macd_line":     (("series", "int", "int"), "num"),
    "macd_signal":   (("series", "int", "int", "int"), "num"),
    "macd_hist":     (("series", "int", "int", "int"), "num"),
    "crosses_above": (("series", "series"), "bool"),
    "crosses_below": (("series", "series"), "bool"),
}
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}
_ARITH = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


class RuleError(ValueError):
    """Raised when a rule is not valid. The message is written for the LLM to act on."""


def grammar_help() -> str:
    """Short description of the language, reused in the agent's tool description."""
    funcs = ", ".join(f"{name}({', '.join(kinds)})" for name, (kinds, _) in FUNCTIONS.items())
    return (f"Prices: {', '.join(PRICE_NAMES)}. Functions: {funcs}. "
            "Operators: + - * /, < <= > >=, and, or, not. Constants: numbers, true, false. "
            "Periods are whole numbers from 1 to 1000; prev(x, k) needs k >= 1. "
            "A rule must be a condition (true/false), e.g. 'ema(close, 20) > ema(close, 50)'. "
            "highest() and lowest() include the current bar, so a breakout compares with the previous bar's value: "
            "'close > prev(highest(high, 20), 1)'.")


def _fail(node: ast.AST, msg: str):
    raise RuleError(f"{msg} (at column {getattr(node, 'col_offset', 0) + 1}). Allowed: {grammar_help()}")


def _check(node: ast.AST) -> str:
    """Validate one node recursively and return its type: 'num' or 'bool'."""
    if isinstance(node, ast.BoolOp):                       # and / or
        for v in node.values:
            if _check(v) != "bool":
                _fail(v, "'and'/'or' need conditions on both sides")
        return "bool"
    if isinstance(node, ast.UnaryOp):
        t = _check(node.operand)
        if isinstance(node.op, ast.Not) and t == "bool":
            return "bool"
        if isinstance(node.op, ast.USub) and t == "num":
            return "num"
        _fail(node, "'not' needs a condition and '-' needs a number")
    if isinstance(node, ast.Compare):                      # also allows chains like 30 < rsi(close, 14) < 70
        for op in node.ops:
            if type(op) not in _COMPARE:
                _fail(node, "only <, <=, >, >= are allowed for comparisons")
        for side in [node.left, *node.comparators]:
            if _check(side) != "num":
                _fail(side, "comparisons need numbers on both sides")
        return "bool"
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _ARITH:
            _fail(node, "only + - * / are allowed")
        if _check(node.left) != "num" or _check(node.right) != "num":
            _fail(node, "arithmetic needs numbers on both sides")
        return "num"
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            _fail(node, f"unknown function '{ast.unparse(node.func)}'")
        name = node.func.id
        kinds, returns = FUNCTIONS[name]
        if node.keywords or len(node.args) != len(kinds):
            _fail(node, f"{name}() takes {len(kinds)} positional arguments: {name}({', '.join(kinds)})")
        for arg, kind in zip(node.args, kinds):
            if kind == "int":
                if not (isinstance(arg, ast.Constant) and type(arg.value) is int and 1 <= arg.value <= MAX_PERIOD):
                    _fail(arg, f"periods in {name}() must be whole numbers from 1 to {MAX_PERIOD}")
            elif kind == "fraction":
                if not (isinstance(arg, ast.Constant) and type(arg.value) is float and 0 < arg.value < 1):
                    _fail(arg, f"{name}() needs a fraction between 0 and 1 here, e.g. 0.3")
            elif _check(arg) != "num":
                _fail(arg, f"{name}() needs a number series here, not a condition")
        if name.startswith("macd") and node.args[1].value >= node.args[2].value:
            _fail(node, f"{name}(): the fast period must be shorter than the slow period")
        return returns
    if isinstance(node, ast.Name):
        if node.id in PRICE_NAMES:
            return "num"
        if node.id in BOOL_NAMES:
            return "bool"
        _fail(node, f"unknown name '{node.id}'")
    if isinstance(node, ast.Constant):
        if type(node.value) is bool:
            return "bool"
        if type(node.value) in (int, float):
            return "num"
        _fail(node, "only numbers and true/false are allowed as constants")
    _fail(node, f"'{type(node).__name__}' is not allowed in a rule")


@dataclass(frozen=True)
class Rule:
    text: str
    tree: ast.Expression

    def evaluate(self, bars: pd.DataFrame) -> pd.Series:
        """Boolean Series aligned to bars.index (True = condition holds at that bar's close)."""
        cache: dict = {}
        out = _eval(self.tree.body, bars, cache)
        if not isinstance(out, pd.Series):                 # e.g. the rule "true"
            out = pd.Series(bool(out), index=bars.index)
        return out.fillna(False).astype(bool)


def parse_rule(text: str) -> Rule:
    if not isinstance(text, str) or not text.strip():
        raise RuleError("a rule must be a non-empty text formula")
    if len(text) > MAX_RULE_LENGTH:
        raise RuleError(f"a rule can be at most {MAX_RULE_LENGTH} characters")
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as e:
        raise RuleError(f"syntax error in rule: {e.msg} (column {e.offset})") from None
    if _check(tree.body) != "bool":
        raise RuleError("a rule must be a condition (true/false), e.g. 'close > ema(close, 200)', not a number")
    return Rule(text=text.strip(), tree=tree)


def _eval(node: ast.AST, bars: pd.DataFrame, cache: dict):
    if isinstance(node, ast.BoolOp):
        vals = [_eval(v, bars, cache) for v in node.values]
        out = vals[0]
        for v in vals[1:]:
            out = (out & v) if isinstance(node.op, ast.And) else (out | v)
        return out
    if isinstance(node, ast.UnaryOp):
        v = _eval(node.operand, bars, cache)
        if isinstance(node.op, ast.USub):
            return -v
        return ~v if isinstance(v, pd.Series) else (not v)
    if isinstance(node, ast.Compare):
        out, left = True, _eval(node.left, bars, cache)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval(comp, bars, cache)
            out = out & _COMPARE[type(op)](left, right)
            left = right
        return out
    if isinstance(node, ast.BinOp):
        return _ARITH[type(node.op)](_eval(node.left, bars, cache), _eval(node.right, bars, cache))
    if isinstance(node, ast.Call):
        key = ast.dump(node)                                # same sub-expression -> computed once
        if key not in cache:
            name = node.func.id
            args = [a.value if FUNCTIONS[name][0][i] in ("int", "fraction") else _eval(a, bars, cache) for i, a in enumerate(node.args)]
            cache[key] = getattr(ind, name)(bars, *args) if name in ("atr", "true_range") else getattr(ind, name)(*args)
        return cache[key]
    if isinstance(node, ast.Name):
        return bars[node.id] if node.id in PRICE_NAMES else BOOL_NAMES[node.id]
    if isinstance(node, ast.Constant):
        return node.value
    raise RuleError(f"cannot evaluate '{type(node).__name__}'")    # unreachable after _check

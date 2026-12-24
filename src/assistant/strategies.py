"""Strategies written by the agent: check them, wait for the user's confirmation, then backtest them.

Flow:  draft(text) -> the app shows describe() with a Confirm button -> confirm(id) -> run(id)
Only the app calls confirm(), when the user presses the button. The agent can draft and run, never confirm.
"""
import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache

from pydantic import ValidationError

from backtest.analysis import full_report
from backtest.config import FORECAST_END, FORECAST_START, BacktestConfig
from backtest.data import load_hourly
from backtest.rules import grammar_help

SIZING_MEANING = {
    "A": "half size while the smoothed forecast says turbulent",
    "B": "size = 1 - P(turbulent)",
    "C": "size = P(calm) + 0.5 x P(normal) + 0.25 x P(turbulent)",
    "D": "volatility target: target volatility / forecast volatility, at most 1",
    "E": "half size while the smoothed forecast says calm",
    "F": "size = 1 - P(calm)",
    "G": "size = 0.25 x P(calm) + 0.5 x P(normal) + P(turbulent)",
}
EXAMPLE = """[meta]
name = "ema_cross_20_50"
description = "Long when the 20-day EMA is above the 50-day EMA, short when below."

[market]
timeframe = "1d"            # 1h, 4h or 1d
direction = "long_short"    # long_short, long_only or short_only

[rules]
long_entry  = "ema(close, 20) > ema(close, 50)"
short_entry = "ema(close, 20) < ema(close, 50)"
# long_exit and short_exit are optional

[exits]                     # optional, fractions of the entry price
stop_loss = 0.05
take_profit = 0.10"""


@lru_cache(maxsize=1)
def _hourly():
    return load_hourly()                    # about 40,000 hourly bars, loaded once


def _pct(x, digits=1):
    return None if x is None else f"{100 * x:.{digits}f}%"


def _num(x, digits=2):
    return None if x is None else f"{x:.{digits}f}"


@dataclass
class Draft:
    config: BacktestConfig
    confirmed: bool = False
    report: dict | None = None             # the full report, for the screen


# A price can never be strictly above the highest value of a window that includes the same bar (or below the
# lowest), so these rules never fire. The usual mistake when writing a breakout; caught before a backtest is run.
_PAIRS = [("close", "close"), ("close", "high"), ("high", "high")]    # (price, window): price <= highest(window)
_NEVER_TRUE = [re.compile(p) for a, b in _PAIRS for p in (
    rf"crosses_above\(\s*{a}\s*,\s*highest\(\s*{b}\s*,", rf"\b{a}\s*>\s*highest\(\s*{b}\s*,")] + [
    re.compile(p) for a, b in [("close", "close"), ("close", "low"), ("low", "low")] for p in (
    rf"crosses_below\(\s*{a}\s*,\s*lowest\(\s*{b}\s*,", rf"\b{a}\s*<\s*lowest\(\s*{b}\s*,")]


def _impossible_breakouts(config) -> str | None:
    """The first rule that compares a price with an extreme of a window containing the same bar, if any."""
    for rule in config.rules.model_dump().values():
        if rule and any(p.search(rule) for p in _NEVER_TRUE):
            return rule
    return None


class StrategyDrafts:
    """The drafts of one conversation, by id. The id is the config's hash, so the same rules get the same id."""

    def __init__(self):
        self._drafts: dict[str, Draft] = {}

    def draft(self, text: str) -> dict:
        """Check a strategy written in TOML. Returns {"id", "description"} or {"error"} for the agent to fix."""
        try:
            raw = tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            return {"error": f"Not valid TOML: {e}. Follow the example format."}
        raw["backtest"] = {**raw.get("backtest", {}), "start": FORECAST_START, "end": FORECAST_END}   # dates are fixed
        try:
            config = BacktestConfig.model_validate(raw)
        except ValidationError as e:
            problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
            return {"error": f"The strategy is not valid: {problems}. Allowed in rules: {grammar_help()}"}
        if never_true := _impossible_breakouts(config):
            return {"error": f"This rule can never be true: {never_true}. highest() and lowest() include the current "
                             "bar, so compare with the previous bar's value instead, e.g. "
                             "'close > prev(highest(high, 20), 1)' or 'close < prev(lowest(low, 20), 1)'."}
        draft_id = config.config_hash()
        self._drafts.setdefault(draft_id, Draft(config))
        return {"id": draft_id, "description": self.describe(draft_id),
                "next_step": "The app shows this description to the user in a box with a Confirm button, so do not repeat it. "
                             "Run only after the user has pressed Confirm."}

    def describe(self, draft_id: str) -> str:
        """Plain English, written by code so that what the user confirms is exactly what will run."""
        c = self._drafts[draft_id].config
        lines = [f"Strategy: {c.meta.name}" + (f" ({c.meta.description})" if c.meta.description else ""),
                 f"Market: BTCUSDT futures, {c.market.timeframe} bars, {c.market.direction.replace('_', ' ')}"]
        for name in ("long_entry", "long_exit", "short_entry", "short_exit"):
            if rule := getattr(c.rules, name):
                lines.append(f"{name.replace('_', ' ').capitalize()}: {rule}")
        e = c.exits
        if e.stop_loss:
            lines.append(f"Stop loss: {_pct(e.stop_loss)} from entry")
        if e.take_profit:
            lines.append(f"Take profit: {_pct(e.take_profit)} from entry")
        if e.take_profit_steps:
            lines.append("Take profit by hours held: " + ", ".join(f"from {h}h {_pct(f)}" for h, f in e.take_profit_steps))
        if e.max_hold_hours:
            lines.append(f"Maximum holding time: {e.max_hold_hours} hours")
        if c.sizing.rule != "none":
            lines.append(f"Position sizing: rule {c.sizing.rule}, {SIZING_MEANING[c.sizing.rule]} ({c.sizing.model})")
        lines.append(f"Period: {c.backtest.start} to {c.backtest.end} (fixed). Fee: {_pct(c.backtest.fee, 2)} per trade.")
        return "\n".join(lines)

    def confirm(self, draft_id: str) -> None:
        """Called by the app when the user presses Confirm. Never exposed to the agent."""
        self._drafts[draft_id].confirmed = True

    def is_known(self, draft_id: str) -> bool:
        return draft_id in self._drafts

    def run(self, draft_id: str) -> dict:
        """Backtest a confirmed draft. Returns a summary for the agent; the full report is kept for the screen."""
        draft = self._drafts.get(draft_id)
        if draft is None:
            return {"error": f"No draft with id {draft_id}. Call draft_strategy first."}
        if not draft.confirmed:
            return {"error": "The user has not pressed Confirm for this strategy yet. Ask them to check the rules and press Confirm."}
        if draft.report is None:
            draft.report = full_report(draft.config, _hourly())
        return summarize(draft.report)

    def report(self, draft_id: str) -> dict | None:
        return self._drafts[draft_id].report

    def listing(self) -> list[dict]:
        """What the app shows: each draft's description, whether it was confirmed, and whether it has run."""
        return [{"id": i, "description": self.describe(i), "confirmed": d.confirmed, "has_report": d.report is not None}
                for i, d in self._drafts.items()]


def summarize(report: dict) -> dict:
    """The parts of the report the agent explains, with every number already formatted."""
    m, ra = report["metrics"], report["regime_analysis"]
    out = {
        "period": f"{report['config']['backtest']['start']} to {report['config']['backtest']['end']}",
        "strategy": {"total return": _pct(m["total_return"]), "annual return": _pct(m["cagr"]),
                     "annual volatility": _pct(m["volatility"]), "Sharpe ratio": _num(m["sharpe"]),
                     "max drawdown": _pct(m["max_drawdown"]), "longest drawdown (days)": m["max_drawdown_days"],
                     "trades": m["trades"], "win rate": _pct(m["win_rate"]), "fees paid": _pct(m["fees_paid"], 2)},
        "buy and hold": {"total return": _pct(m["benchmark_total_return"]), "Sharpe ratio": _num(m["benchmark_sharpe"]),
                         "max drawdown": _pct(m["benchmark_max_drawdown"])},
    }
    if not ra["available"]:
        out["regime analysis"] = ra["reason"]
        return out
    out["by predicted regime (HAR, smoothed call)"] = {
        name: {"days": r["days"], "share of days": _pct(r["share_of_days"]), "annual return": _pct(r["ann_return"]),
               "Sharpe ratio": _num(r["sharpe"]), "trades entered": r["trades_entered"],
               "average trade": _pct(r["avg_trade_return"])}
        for name, r in ra["by_predicted_regime"]["har"].items()}
    sizing = ra["sizing_comparison"]
    out["sizing rules with HAR (same period)"] = {
        "no sizing": {"total return": _pct(sizing["none"]["total_return"]), "Sharpe ratio": _num(sizing["none"]["sharpe"]),
                      "max drawdown": _pct(sizing["none"]["max_drawdown"])},
        **{f"rule {r}: {SIZING_MEANING[r]}": {"total return": _pct(s["total_return"]), "Sharpe ratio": _num(s["sharpe"]),
                                              "max drawdown": _pct(s["max_drawdown"]),
                                              "higher Sharpe and smaller drawdown than no sizing": s["helped"]}
           for r in "ABCDEFG" if (s := sizing[f"har_{r}"])}}
    out["note"] = "The same rules with the persistence baseline, the trades and the equity curve are in the full report on screen."
    out["warnings"] = ra["warnings"]
    out["caveats"] = ra["caveats"]
    return out

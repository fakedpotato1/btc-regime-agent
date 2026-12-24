"""Step 5a: drafts, the Confirm lock, the number check and a full scripted agent turn (no key, no network)."""
import pytest
from haystack import component
from haystack.dataclasses import ChatMessage, ToolCall

from assistant.agent import BUSY, UNCHECKED, make_agent, respond, unsupported_numbers
from assistant.strategies import StrategyDrafts, summarize
from backtest.config import FORECAST_END, FORECAST_START
from backtest.data import REPO

GOOD = """[meta]
name = "ema"
[market]
timeframe = "4h"
[rules]
long_entry = "ema(close, 20) > ema(close, 50)"
short_entry = "ema(close, 20) < ema(close, 50)"
[exits]
stop_loss = 0.05
[backtest]
start = "2020-05-01"
end = "2021-01-01"
"""


def test_valid_draft_gets_an_id_and_fixed_dates():
    drafts = StrategyDrafts()
    out = drafts.draft(GOOD)
    assert "error" not in out and drafts.draft(GOOD)["id"] == out["id"]               # same rules, same id
    assert f"{FORECAST_START} to {FORECAST_END} (fixed)" in out["description"]          # the user's dates are ignored
    assert "Stop loss: 5.0% from entry" in out["description"]


@pytest.mark.parametrize("text, words", [("not = toml = at all", "Not valid TOML"),
                                         (GOOD.replace("ema(close, 50)", "bollinger(close, 20)", 1), "Allowed in rules")])
def test_invalid_drafts_explain_what_to_fix(text, words):
    assert words in StrategyDrafts().draft(text)["error"]


@pytest.mark.parametrize("entry, ok", [
    ("crosses_above(close, highest(close, 55))", False),      # the current bar is in the window: never true
    ("close > highest(high, 20)", False),
    ("close < lowest(low, 20)", False),
    ("close > prev(highest(close, 55), 1)", True),             # the correct breakout
    ("close >= highest(close, 20)", True),                     # a new high is possible
    ("close > 0.9 * highest(close, 50)", True)])
def test_breakouts_that_can_never_fire_are_rejected(entry, ok):
    out = StrategyDrafts().draft(GOOD.replace("ema(close, 20) > ema(close, 50)", entry))
    assert ("error" not in out) == ok
    if not ok:
        assert "can never be true" in out["error"] and "prev(highest(high, 20), 1)" in out["error"]


def test_backtest_needs_the_confirm_button():
    drafts = StrategyDrafts()
    draft_id = drafts.draft(GOOD)["id"]
    assert "not pressed Confirm" in drafts.run(draft_id)["error"]
    assert "No draft" in drafts.run("made-up-id")["error"]


@pytest.mark.skipif(not (REPO / "data" / "raw" / "binance_btcusdt_1h.parquet").exists(), reason="price data is local only")
def test_confirmed_run_gives_a_formatted_summary():
    drafts = StrategyDrafts()
    draft_id = drafts.draft(GOOD)["id"]
    drafts.confirm(draft_id)
    summary = drafts.run(draft_id)
    assert summary["period"] == f"{FORECAST_START} to {FORECAST_END}"
    assert summary["strategy"]["total return"].endswith("%") and set(summary["by predicted regime (HAR, smoothed call)"]) == {"calm", "normal", "turbulent"}
    assert "trades" not in summarize(drafts.report(draft_id)) and "equity_curve" not in summary       # kept off the agent's input
    assert drafts.report(draft_id)["trades"]                                           # full report kept for the screen


def test_number_check():
    history = [ChatMessage.from_user("Test my 20/50 EMA idea"),
               ChatMessage.from_tool('{"total return": "38.7%", "Sharpe ratio": "0.58"}', origin=ToolCall(tool_name="run_backtest", arguments={}))]
    assert unsupported_numbers("It returned 38.7% with a Sharpe of 0.58 on the 20/50 EMA, over 3 regimes.", history) == []
    assert unsupported_numbers("It returned 41.2%, roughly 0.6 Sharpe.", history) == ["0.6", "41.2"]


@component
class Scripted:
    """Plays a list of replies: a dict is a tool call, a string is a text answer."""

    def __init__(self, *steps):
        self.steps, self.seen = list(steps), []

    @component.output_types(replies=list[ChatMessage])
    def run(self, messages, tools=None, **kwargs):
        self.seen.append(messages)
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, dict):
            return {"replies": [ChatMessage.from_assistant(tool_calls=[ToolCall(**step)])]}
        return {"replies": [ChatMessage.from_assistant(step)]}


class NoForecast:
    def forecast(self):
        raise AssertionError("not needed")


def agent_with(llm, drafts=None):
    return make_agent(llm=llm, forecaster=NoForecast(), drafts=drafts or StrategyDrafts(), answer_fn=lambda q: None)


def test_agent_cannot_run_an_unconfirmed_strategy():
    draft_id = StrategyDrafts().draft(GOOD)["id"]
    llm = Scripted({"tool_name": "draft_strategy", "arguments": {"strategy_toml": GOOD}},
                   {"tool_name": "run_backtest", "arguments": {"draft_id": draft_id}},
                   "Please check the rules and press Confirm.")
    out = respond(agent_with(llm), [ChatMessage.from_user("Test a 20/50 EMA cross on 4h with a 5% stop")])
    assert out["tools"] == ["draft_strategy", "run_backtest"]
    assert "not pressed Confirm" in llm.seen[-1][-1].tool_call_result.result
    assert out["reply"] == "Please check the rules and press Confirm."


def test_made_up_number_gets_one_retry_then_a_note():
    fixed = Scripted("Sharpe was 9.99.", "I have no figures yet.")
    assert respond(agent_with(fixed), [ChatMessage.from_user("How good is it?")])["reply"] == "I have no figures yet."
    assert "9.99" in fixed.seen[-1][-1].text
    stubborn = Scripted("Sharpe was 9.99.", "Still 9.99.")
    assert respond(agent_with(stubborn), [ChatMessage.from_user("How good is it?")])["reply"] == "Still 9.99." + UNCHECKED


def test_all_models_down():
    out = respond(agent_with(Scripted(RuntimeError("All 3 chat generators failed"))), [ChatMessage.from_user("Hi")])
    assert out["reply"] == BUSY

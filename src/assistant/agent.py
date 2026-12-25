"""The Haystack agent with four tools, and respond(): one user turn, with the number check.

The agent decides which tool to call and explains the result. It never confirms a backtest: only the app does
that (StrategyDrafts.confirm), when the user presses the Confirm button.
"""
from .llm import make_llm                                   # first: it switches Haystack telemetry off

import re

from haystack.components.agents import Agent
from haystack.dataclasses import ChatMessage

from regime import RegimeForecaster

from .strategies import StrategyDrafts
from .predict_client import PredictApiClient
from .tools import backtest_tool, draft_tool, predict_tool, search_tool

SYSTEM_PROMPT = """You are a Bitcoin risk assistant. You explain volatility, backtests and trading risk.
You do not give personal financial advice and you never predict price direction.

Which tool to use:
- predict_regime: only when the user asks about the current or coming volatility regime.
- search_documents: only when the user asks what research, regulators, the documents or this project say.
- draft_strategy: when the user describes a trading strategy to test. Translate it into the rule language.
  If it returns an error, fix the strategy and try again, at most twice. If the idea cannot be expressed,
  say exactly which part is not supported and do not quietly replace it with something else.
- run_backtest: only for a drafted strategy. If it says the user has not pressed Confirm, ask them to check the
  rules shown in the app and press Confirm. Never say a strategy was tested before you have its results.
- Otherwise answer briefly without tools, or say what you can help with.

Rules for every reply:
- Every number you write must be copied exactly from a tool result in this conversation or from the user's message.
  Never calculate, round, estimate or recall a number yourself.
- After a draft, do not repeat its rules: the app already shows them in a box with a Confirm button. In one or two
  sentences, say the strategy is drafted, mention any choice you made that the user did not state (for example the
  timeframe), and ask them to check the rules in the box and press Confirm.
- When you give a forecast, keep it to two or three short sentences: the dates, the most likely regime with the HAR
  model's probability and the simple baseline's (next week = this week; the tool calls it persistence), and that
  the model has not been shown to beat that baseline.
- When you explain a backtest, the app already shows the full report under your reply (headline figures, charts,
  tables, caveats), so do not repeat its figures. Write at most three short sentences in plain words: whether it beat
  buy and hold and why (for example "lower return but much smaller losses"), the predicted regime where it did best
  and worst, and whether any sizing rule had both a higher Sharpe ratio and a smaller drawdown than no sizing (never
  say regime sizing helps in general). No bullet lists, headings or closing summary.
- When you use search_documents, keep its citations and list its sources (title and page).
- If a tool fails for a reason that waiting could fix, say the request cannot be completed right now and suggest
  trying again later. If the information is simply not available, say so; do not suggest trying again.
- Be clear and brief, in plain English."""

MAX_STEPS = 8
BUSY = "The language model is busy or over its free daily limit right now. Please try again in a few minutes."
UNCHECKED = ("\n\n(Note: some figures in this reply could not be matched to a tool result, "
             "so please check them against the report on screen.)")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def make_agent(llm=None, forecaster: RegimeForecaster | None = None, drafts: StrategyDrafts | None = None,
               answer_fn=None) -> Agent:
    if answer_fn is None:
        from rag.answer import answer as answer_fn
    drafts = drafts if drafts is not None else StrategyDrafts()
    tools = [predict_tool(forecaster or PredictApiClient()), search_tool(answer_fn), draft_tool(drafts), backtest_tool(drafts)]
    return Agent(chat_generator=llm or make_llm(), tools=tools, system_prompt=SYSTEM_PROMPT, max_agent_steps=MAX_STEPS)


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in NUMBER.findall(text)}


def unsupported_numbers(reply: str, messages: list[ChatMessage]) -> list[str]:
    """Numbers in the reply that appear in no tool result and no user message. Small counts (0-10) are allowed."""
    known = set()
    for m in messages:
        known |= _numbers(m.text or "") if m.is_from("user") else set()
        for result in m.tool_call_results or []:
            known |= _numbers(result.result if isinstance(result.result, str) else str(result.result))
    return sorted(n for n in _numbers(reply) - known if not (n.isdigit() and int(n) <= 10))


def respond(agent: Agent, history: list[ChatMessage]) -> dict:
    """Run one user turn. history: the conversation so far, ending with the user's new message (no system message).
    Returns the reply, the full message list to keep for the next turn, and which tools were called."""
    try:
        messages = agent.run(messages=history)["messages"]
        reply = messages[-1].text or ""
        if bad := unsupported_numbers(reply, messages):
            correction = ChatMessage.from_user(f"Your reply contains numbers that are not in any tool result: {', '.join(bad)}. "
                                               "Rewrite it using only numbers copied exactly from the tool results.")
            retry = agent.run(messages=[m for m in messages if not m.is_from("system")] + [correction])["messages"]
            reply = retry[-1].text or ""
            if unsupported_numbers(reply, [m for m in retry if m.text != correction.text]):   # the correction names the bad numbers
                reply += UNCHECKED
            messages = messages[:-1] + [ChatMessage.from_assistant(reply)]
    except RuntimeError:                                     # every model in the list failed
        return {"reply": BUSY, "messages": history, "tools": []}
    messages = [m for m in messages if not m.is_from("system")]
    tools = [c.tool_name for m in messages[len(history):] for c in (m.tool_calls or [])]
    return {"reply": reply, "messages": messages, "tools": tools}

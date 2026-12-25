"""The agent's four tools. Each returns JSON text; every number the assistant quotes must come from one.

Numbers are formatted here ("93%"), not by the LLM, so that the number check in agent.py can find them.
"""
import json

from haystack.tools import Tool

from backtest.rules import grammar_help
from regime import ForecastUnavailable, RegimeForecaster

from .strategies import EXAMPLE, StrategyDrafts


def _percentages(forecast: dict) -> dict:
    """Probabilities and volatilities as whole-number percentages, e.g. 0.9294 -> "93%"."""
    out = dict(forecast)
    for key in ("har", "persistence", "volatility"):
        if key in out:
            out[key] = {k: f"{round(100 * v)}%" if isinstance(v, float) else v for k, v in out[key].items()}
    return out


def predict_tool(forecaster: RegimeForecaster) -> Tool:
    """forecaster: in the app a PredictApiClient, which calls GET /predict; in tests a fake."""
    def predict_regime() -> str:
        try:
            return json.dumps(_percentages(forecaster.forecast()))
        except ForecastUnavailable as e:
            return json.dumps({"error": str(e)})

    return Tool(
        name="predict_regime",
        description=("Bitcoin volatility regime forecast (calm, normal or turbulent) for the next 7 days, from the latest "
                     "completed day of prices: HAR model and persistence baseline probabilities, the current regime, "
                     "a note on how to read the call, and a disclaimer. It says nothing about price direction. "
                     "Use it only when the user asks about the current or coming regime. Takes no arguments."),
        parameters={"type": "object", "properties": {}},
        function=predict_regime,
    )


def search_tool(answer_fn) -> Tool:
    """answer_fn(question) -> {"found", "answer", "sources"}: the checked, cited answer from rag.answer."""
    def search_documents(question: str) -> str:
        out = answer_fn(question)
        sources = [{"n": s["n"], "source": s["title"], "authors": s["authors"], "year": s["year"], "kind": s["kind"],
                    "page": s["page"], "link": s["link"]} for s in out["sources"]]
        return json.dumps({"found": out["found"], "answer": out["answer"], "sources": sources})

    return Tool(
        name="search_documents",
        description=("Answer a question from this app's 15 documents: research papers and regulator bulletins on crypto "
                     "trading risk, our summaries of papers, and this project's own model card, model notes and strategy "
                     "guide. Returns an answer with numbered citations and its sources. Use it only when the user asks "
                     "what research, regulators, the documents or this project say. Pass the user's question in full."),
        parameters={"type": "object", "properties": {"question": {"type": "string", "description": "The question to answer."}},
                    "required": ["question"]},
        function=search_documents,
    )


def draft_tool(drafts: StrategyDrafts) -> Tool:
    def draft_strategy(strategy_toml: str) -> str:
        return json.dumps(drafts.draft(strategy_toml))

    return Tool(
        name="draft_strategy",
        description=("Check a trading strategy the user described, written in TOML, and get a plain-English description and "
                     "an id. It does NOT run the backtest. If it returns an error, fix the TOML and call it again (at most "
                     "twice); if the idea cannot be expressed, tell the user what is not supported. Do not include dates: "
                     "every backtest runs on the same fixed period.\n"
                     f"Rule language: {grammar_help()}\n"
                     "Stop loss and take profit are fractions of the entry price (0.05 = 5%). Optional [sizing] with rule "
                     "A-G is allowed but not needed: every report already compares all sizing rules.\n"
                     f"Example:\n{EXAMPLE}"),
        parameters={"type": "object", "properties": {"strategy_toml": {"type": "string", "description": "The strategy in TOML."}},
                    "required": ["strategy_toml"]},
        function=draft_strategy,
    )


def backtest_tool(drafts: StrategyDrafts) -> Tool:
    def run_backtest(draft_id: str) -> str:
        return json.dumps(drafts.run(draft_id))

    return Tool(
        name="run_backtest",
        description=("Backtest a strategy drafted with draft_strategy, by its id. It works only after the user has pressed "
                     "Confirm in the app; otherwise it returns an error, and you must ask the user to check the rules and "
                     "press Confirm. Returns results, the split by predicted regime, a comparison of sizing rules, warnings "
                     "and caveats, with numbers already formatted."),
        parameters={"type": "object", "properties": {"draft_id": {"type": "string", "description": "The id from draft_strategy."}},
                    "required": ["draft_id"]},
        function=run_backtest,
    )

"""Agent wiring, tested with a scripted stand-in for the LLM (no key, no network)."""
import json

import pytest
from assistant.agent import SYSTEM_PROMPT, make_agent
from assistant.llm import MODELS, MissingKey, make_llm
from haystack import component
from haystack.components.generators.chat import FallbackChatGenerator
from haystack.dataclasses import ChatMessage, ToolCall

from regime import ForecastUnavailable


@component
class ScriptedLLM:
    """Asks for the tool first, then repeats what the tool returned."""

    def __init__(self):
        self.seen = []

    @component.output_types(replies=list[ChatMessage])
    def run(self, messages: list[ChatMessage], tools=None, **kwargs):
        self.seen.append((messages, [t.name for t in tools or []]))
        results = [r.result for m in messages for r in (m.tool_call_results or [])]
        if results:
            return {"replies": [ChatMessage.from_assistant("Tool said: " + results[-1])]}
        return {"replies": [ChatMessage.from_assistant(tool_calls=[ToolCall(tool_name="predict_regime", arguments={})])]}


class FakeForecaster:
    def __init__(self, error=None):
        self.error = error

    def forecast(self):
        if self.error:
            raise ForecastUnavailable(self.error)
        return {"har": {"turbulent": 0.93}, "warning": None}


def ask(forecaster):
    llm = ScriptedLLM()
    out = make_agent(llm=llm, forecaster=forecaster, answer_fn=lambda q: None).run(messages=[ChatMessage.from_user("Regime next week?")])
    return llm, out["messages"]


def test_agent_calls_the_tool_and_gets_its_numbers():
    llm, messages = ask(FakeForecaster())
    assert llm.seen[0][1] == ["predict_regime", "search_documents", "draft_strategy", "run_backtest"]
    assert llm.seen[0][0][0].text == SYSTEM_PROMPT
    assert json.loads(messages[-1].text.removeprefix("Tool said: "))["har"]["turbulent"] == "93%"      # formatted by the tool


def test_forecast_failure_reaches_the_llm_as_a_message():
    _, messages = ask(FakeForecaster(error="Prices are 5 days behind."))
    assert "Prices are 5 days behind." in messages[-1].text


@pytest.mark.parametrize("content", ["", "GEMINI_API_KEY=\n"])
def test_missing_key_has_a_clear_message(tmp_path, monkeypatch, content):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    (tmp_path / ".env").write_text(content)
    with pytest.raises(MissingKey, match=".env.example"):
        make_llm(tmp_path / ".env")


def test_fallback_model_takes_over():
    @component
    class RateLimited:
        @component.output_types(replies=list[ChatMessage])
        def run(self, messages: list[ChatMessage], tools=None, **kwargs):
            raise RuntimeError("429 quota")

    out = make_agent(llm=FallbackChatGenerator([RateLimited(), ScriptedLLM()]), forecaster=FakeForecaster(), answer_fn=lambda q: None).run(
        messages=[ChatMessage.from_user("Regime next week?")])
    assert "93%" in out["messages"][-1].text


def test_models_are_tried_in_the_listed_order(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    models = [g.to_dict()["init_parameters"]["model"] for g in make_llm(tmp_path / ".env").chat_generators]
    assert models == MODELS and len(models) >= 2

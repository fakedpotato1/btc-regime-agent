"""The API, with fakes for the database, the forecast, the documents and Gemini (no Docker, key or network needed),
plus one test of the real MongoDB storage (skipped when MongoDB is not running)."""
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from haystack import component
from haystack.dataclasses import ChatMessage, ToolCall
from pymongo import MongoClient
from pymongo.errors import PyMongoError, ServerSelectionTimeoutError

from api.main import Services, app, get_services
from api.storage import Storage
from rag.store import mongo_uri
from regime import ForecastUnavailable

STRATEGY = """[meta]
name = "ema_daily"
[market]
timeframe = "1d"
[rules]
long_entry = "ema(close, 20) > ema(close, 50)"
short_entry = "ema(close, 20) < ema(close, 50)"
"""


class MemoryStorage:
    """Stands in for Storage: same methods, kept in dictionaries."""

    def __init__(self):
        self.saved, self.saved_reports = {}, {}

    def ping(self):
        return True

    def load_messages(self, cid):
        return list(self.saved.get(cid, []))

    def save_messages(self, cid, messages):
        self.saved[cid] = list(messages)

    def save_report(self, cid, draft_id, report):
        self.saved_reports.setdefault(f"{cid}-{draft_id}", {"_id": f"{cid}-{draft_id}", "conversation_id": cid,
                                                             "draft_id": draft_id, "report": report,
                                                             "created": datetime.now(timezone.utc)})
        return f"{cid}-{draft_id}"

    def load_report(self, report_id):
        return self.saved_reports.get(report_id)

    def report_ids(self, cid):
        return [r["_id"] for r in self.saved_reports.values() if r["conversation_id"] == cid]


class Forecaster:
    def __init__(self, fail=False):
        self.fail = fail

    def forecast(self):
        if self.fail:
            raise ForecastUnavailable("Prices are more than 2 days old.")
        return {"har": {"calm": 0.01, "normal": 0.06, "turbulent": 0.93}}


@component
class Scripted:
    """A pretend Gemini: a dict step is a tool call, a string step is the reply. A callable step builds the call."""

    def __init__(self, *steps):
        self.steps = list(steps)

    @component.output_types(replies=list[ChatMessage])
    def run(self, messages, tools=None, **kwargs):
        step = self.steps.pop(0)
        step = step(messages) if callable(step) else step
        if isinstance(step, dict):
            return {"replies": [ChatMessage.from_assistant(tool_calls=[ToolCall(**step)])]}
        return {"replies": [ChatMessage.from_assistant(step)]}


def client_with(**parts):
    services = Services(storage=parts.pop("storage", MemoryStorage()), forecaster=parts.pop("forecaster", Forecaster()),
                        answer_fn=parts.pop("answer_fn", lambda q: {"found": False, "answer": "not found", "sources": []}), **parts)
    app.dependency_overrides[get_services] = lambda: services
    return TestClient(app), services


@pytest.fixture(autouse=True)
def reset():
    yield
    app.dependency_overrides.clear()


def test_predict_and_its_failure():
    client, _ = client_with()
    assert client.get("/predict").json()["har"]["turbulent"] == 0.93
    client, _ = client_with(forecaster=Forecaster(fail=True))
    response = client.get("/predict")
    assert response.status_code == 503 and "2 days" in response.json()["detail"]


def test_ask_checks_its_input():
    client, _ = client_with(answer_fn=lambda q: {"found": True, "answer": f"About {q} [1].", "sources": []})
    assert client.post("/ask", json={"question": "stops"}).json()["answer"] == "About stops [1]."
    assert client.post("/ask", json={"question": ""}).status_code == 422


def last_tool_result(messages):
    return messages[-1].tool_call_result.result


def test_chat_draft_confirm_backtest_and_report():
    def run_call(messages):                       # take the draft id from the earlier draft_strategy result
        import json
        draft_id = next(json.loads(m.tool_call_result.result)["id"] for m in messages if m.tool_call_result
                        and m.tool_call_result.origin.tool_name == "draft_strategy")
        return {"tool_name": "run_backtest", "arguments": {"draft_id": draft_id}}

    llm = Scripted({"tool_name": "draft_strategy", "arguments": {"strategy_toml": STRATEGY}},
                   "Please check the rules and press Confirm.",
                   run_call, "Here are the results.")
    client, services = client_with(llm=llm)

    first = client.post("/chat", json={"message": "Test a daily 20/50 EMA strategy"}).json()
    cid, draft = first["conversation_id"], first["drafts"][0]
    assert first["tools"] == ["draft_strategy"] and draft["confirmed"] is False and first["reports"] == []

    assert client.post(f"/conversations/{cid}/drafts/{draft['id']}/confirm").json()["confirmed"] is True
    second = client.post("/chat", json={"message": "I pressed Confirm.", "conversation_id": cid}).json()
    assert second["tools"] == ["run_backtest"] and second["reply"] == "Here are the results."
    assert second["reports"] == [f"{cid}-{draft['id']}"]

    report = client.get(f"/reports/{second['reports'][0]}").json()["report"]
    assert report["trades"] and report["regime_analysis"]["available"]
    saved = client.get(f"/conversations/{cid}").json()
    assert saved["reports"] == second["reports"]
    texts = [m["text"] for m in saved["messages"]]
    assert texts == ["Test a daily 20/50 EMA strategy", "Please check the rules and press Confirm.",
                     "I pressed Confirm.", "Here are the results."]


def test_unknown_things_give_404():
    client, _ = client_with()
    assert client.post("/conversations/abc/drafts/xyz/confirm").status_code == 404
    assert client.get("/conversations/abc").status_code == 404
    assert client.get("/reports/abc-xyz").status_code == 404
    assert client.post("/chat", json={"message": "hi", "conversation_id": "bad id!"}).status_code == 422


def test_database_down_gives_503():
    class Down(MemoryStorage):
        def load_messages(self, cid):
            raise ServerSelectionTimeoutError("no server")

    client, _ = client_with(storage=Down(), llm=Scripted("hello"))
    response = client.post("/chat", json={"message": "hi"})
    assert response.status_code == 503 and "try again later" in response.json()["detail"]


def test_real_mongodb_storage_round_trip():
    client = MongoClient(mongo_uri(), serverSelectionTimeoutMS=1500)
    try:
        client.admin.command("ping")
    except PyMongoError:
        pytest.skip("MongoDB is not running")
    client.drop_database("regime_test")
    storage = Storage(client["regime_test"])
    messages = [ChatMessage.from_user("hi"),
                ChatMessage.from_tool('{"a": 1}', origin=ToolCall(tool_name="predict_regime", arguments={}, id="1"))]
    storage.save_messages("c1", messages)
    assert storage.load_messages("c1") == messages
    report_id = storage.save_report("c1", "d1", {"metrics": {"sharpe": 0.5}})
    storage.save_report("c1", "d1", {"metrics": {"sharpe": 9.9}})           # a second save keeps the first copy
    assert storage.load_report(report_id)["report"]["metrics"]["sharpe"] == 0.5
    storage.save_report("c1", "d2", {})
    assert storage.report_ids("c1") == [report_id, "c1-d2"] and storage.report_ids("other") == []
    client.drop_database("regime_test")

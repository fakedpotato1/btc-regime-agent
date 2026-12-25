"""The backend: a FastAPI app that the Streamlit frontend (step 6) calls over HTTP.

Run locally:   uvicorn api.main:app --app-dir src --reload      then open http://127.0.0.1:8000/docs

Endpoints
  GET  /health                                    is the database up, are the documents and prices ready
  GET  /predict                                   next week's regime forecast (no LLM)
  POST /ask                                       one cited answer from the documents (one LLM request)
  POST /chat                                      one turn with the agent; starts a conversation if none is given
  POST /conversations/{cid}/drafts/{id}/confirm   the Confirm button: allows that strategy to be backtested
  GET  /conversations/{cid}                       the conversation so far, for redrawing the chat
  GET  /reports/{report_id}                       a full backtest report (trades, equity curve) for charts
"""
import uuid
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from haystack.dataclasses import ChatMessage
from pydantic import BaseModel, Field
from pymongo.errors import PyMongoError

from assistant.agent import make_agent, respond
from assistant.predict_client import PredictApiClient
from assistant.strategies import StrategyDrafts
from backtest.data import PRICES_FILE
from regime import ForecastUnavailable, RegimeForecaster

from .storage import Storage

ID_PATTERN = r"^[A-Za-z0-9-]{1,64}$"

app = FastAPI(title="BTC volatility regime assistant",
              description="Regime forecast, cited answers from documents, and confirmed strategy backtests.")


class Services:
    """Everything the endpoints need, created once. Tests replace parts with fakes (dependency injection again)."""

    def __init__(self, storage=None, forecaster=None, answer_fn=None, llm=None):
        self.storage = storage or Storage()
        self.forecaster = forecaster or RegimeForecaster()          # computes the forecast for GET /predict
        # The agent's prediction tool calls GET /predict over HTTP; tests give a fake forecaster for both
        self.agent_forecaster = forecaster or PredictApiClient()
        if answer_fn is None:
            from rag.answer import answer as answer_fn
        self.answer_fn = answer_fn
        self.llm = llm                                   # None: make_agent builds the Gemini fallback list
        self.drafts: dict[str, StrategyDrafts] = {}      # per conversation, in memory: lost on restart

    def drafts_for(self, conversation_id: str) -> StrategyDrafts:
        return self.drafts.setdefault(conversation_id, StrategyDrafts())

    def agent_for(self, conversation_id: str):
        return make_agent(llm=self.llm, forecaster=self.agent_forecaster, drafts=self.drafts_for(conversation_id),
                          answer_fn=self.answer_fn)


@lru_cache(maxsize=1)
def get_services() -> Services:
    return Services()


@app.exception_handler(PyMongoError)
def database_down(request: Request, exc: PyMongoError):
    return JSONResponse(status_code=503, content={"detail": "The database is not available right now. Please try again later."})


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, pattern=ID_PATTERN)


@app.get("/health")
def health(services: Services = Depends(get_services)):
    try:
        database = services.storage.ping()
    except PyMongoError:
        database = False
    passages = services.storage.conversations.database["passages"].estimated_document_count() if database else 0
    return {"database": database, "document_passages": passages, "prices": PRICES_FILE.exists()}


@app.get("/predict")
def predict(services: Services = Depends(get_services)):
    try:
        return services.forecaster.forecast()
    except ForecastUnavailable as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/ask")
def ask(body: AskRequest, services: Services = Depends(get_services)):
    return services.answer_fn(body.question)


@app.post("/chat")
def chat(body: ChatRequest, services: Services = Depends(get_services)):
    cid = body.conversation_id or uuid.uuid4().hex
    history = services.storage.load_messages(cid) + [ChatMessage.from_user(body.message)]
    out = respond(services.agent_for(cid), history)
    services.storage.save_messages(cid, out["messages"])
    drafts = services.drafts_for(cid)
    reports = [services.storage.save_report(cid, d["id"], drafts.report(d["id"])) for d in drafts.listing() if d["has_report"]]
    return {"conversation_id": cid, "reply": out["reply"], "tools": out["tools"], "drafts": drafts.listing(), "reports": reports}


@app.post("/conversations/{cid}/drafts/{draft_id}/confirm")
def confirm(cid: str, draft_id: str, services: Services = Depends(get_services)):
    drafts = services.drafts.get(cid)
    if drafts is None or not drafts.is_known(draft_id):
        raise HTTPException(status_code=404, detail="This strategy draft was not found. It may have expired after a "
                                                    "restart: ask the assistant to draft it again.")
    drafts.confirm(draft_id)
    return {"confirmed": True, "id": draft_id, "description": drafts.describe(draft_id)}


@app.get("/conversations/{cid}")
def conversation(cid: str, services: Services = Depends(get_services)):
    messages = services.storage.load_messages(cid)
    if not messages:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    shown = [{"role": m.role.value, "text": m.text} for m in messages if m.text and m.role.value in ("user", "assistant")]
    drafts = services.drafts.get(cid)
    return {"conversation_id": cid, "messages": shown, "drafts": drafts.listing() if drafts else [],
            "reports": services.storage.report_ids(cid)}


@app.get("/reports/{report_id}")
def report(report_id: str, services: Services = Depends(get_services)):
    saved = services.storage.load_report(report_id)
    if saved is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    return {"id": saved["_id"], "conversation_id": saved["conversation_id"], "draft_id": saved["draft_id"],
            "created": saved["created"].isoformat(), "report": saved["report"]}

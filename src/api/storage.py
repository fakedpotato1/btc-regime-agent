"""What the API keeps in MongoDB: conversations (every message, tool calls included) and backtest reports.

Both live in the same database as the document passages (rag/store.py), in their own collections.
"""
from datetime import datetime, timezone

from haystack.dataclasses import ChatMessage
from pymongo import MongoClient

from rag.store import DATABASE, mongo_uri


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Storage:
    def __init__(self, database=None):
        """database: a pymongo database. Tests pass a separate one so they never touch the app's data."""
        if database is None:
            database = MongoClient(mongo_uri(), serverSelectionTimeoutMS=3000)[DATABASE]
        self.conversations = database["conversations"]
        self.reports = database["reports"]

    def ping(self) -> bool:
        self.conversations.database.client.admin.command("ping")
        return True

    # --- conversations ---
    def load_messages(self, conversation_id: str) -> list[ChatMessage]:
        saved = self.conversations.find_one({"_id": conversation_id})
        return [ChatMessage.from_dict(m) for m in saved["messages"]] if saved else []

    def save_messages(self, conversation_id: str, messages: list[ChatMessage]) -> None:
        self.conversations.update_one({"_id": conversation_id},
                                      {"$set": {"messages": [m.to_dict() for m in messages], "updated": _now()},
                                       "$setOnInsert": {"created": _now()}}, upsert=True)

    # --- reports ---
    def save_report(self, conversation_id: str, draft_id: str, report: dict) -> str:
        """Save once per conversation and draft; running the same draft again keeps the first copy."""
        report_id = f"{conversation_id}-{draft_id}"
        self.reports.update_one({"_id": report_id},
                                {"$setOnInsert": {"conversation_id": conversation_id, "draft_id": draft_id,
                                                  "created": _now(), "report": report}}, upsert=True)
        return report_id

    def load_report(self, report_id: str) -> dict | None:
        return self.reports.find_one({"_id": report_id})

    def report_ids(self, conversation_id: str) -> list[str]:
        """The conversation's saved reports, oldest first, so the page can redraw them after a reload."""
        found = self.reports.find({"conversation_id": conversation_id}, {"_id": 1}).sort("created", 1)
        return [r["_id"] for r in found]

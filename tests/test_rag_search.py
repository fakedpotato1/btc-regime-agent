"""Search against the running database (skipped when MongoDB is not up)."""
import pytest
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from rag import store
from rag.search import search


@pytest.fixture(scope="module", autouse=True)
def database():
    client = MongoClient(store.mongo_uri(), serverSelectionTimeoutMS=1500)
    try:
        client.admin.command("ping")
    except PyMongoError:
        pytest.skip("MongoDB is not running")
    store.build()


@pytest.mark.parametrize("mode", ["meaning", "keywords", "hybrid"])
def test_returns_five_distinct_citable_passages(mode):
    found = search("How does a trailing stop work?", mode=mode)
    assert len(found) == 5 and len({d.id for d in found}) == 5
    assert all(d.meta["title"] and d.content for d in found)


def test_same_question_same_answer():
    q = "Do bitcoin futures give me actual bitcoin?"
    assert [d.id for d in search(q)] == [d.id for d in search(q)]

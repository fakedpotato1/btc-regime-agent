"""Storing passages. The database tests are skipped when MongoDB is not running (docker compose up -d)."""
import dataclasses

import pytest
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from rag import store
from rag.chunk import chunk_all


def test_fingerprint_changes_with_the_text():
    passages = chunk_all()
    assert store.fingerprint(passages) == store.fingerprint(chunk_all())
    edited = [dataclasses.replace(passages[0], content=passages[0].content + " edited"), *passages[1:]]
    assert store.fingerprint(edited) != store.fingerprint(passages)


@pytest.fixture(scope="module")
def collection():
    client = MongoClient(store.mongo_uri(), serverSelectionTimeoutMS=1500)
    try:
        client.admin.command("ping")
    except PyMongoError:
        pytest.skip("MongoDB is not running")
    assert store.build()["passages"] > 0
    yield client[store.DATABASE][store.COLLECTION]
    client.close()


def test_every_passage_is_stored_with_its_embedding_and_citation(collection):
    passages = chunk_all()
    saved = {d["id"]: d for d in collection.find()}
    assert set(saved) == {d.id for d in passages}
    for d in passages:
        assert saved[d.id]["content"] == d.content and saved[d.id]["meta"] == d.meta
        assert len(saved[d.id]["embedding"]) == store.DIMENSIONS


def test_second_build_does_nothing(collection):
    assert store.build()["rebuilt"] is False

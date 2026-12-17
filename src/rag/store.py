"""Embed the passages and keep them in MongoDB, with one index for meaning and one for keywords.

Run `python -m rag.store` (the app's setup container will do this). It is safe to repeat: a fingerprint of
the passages and the embedding model is saved, and nothing is done when it has not changed.
"""
import hashlib
import os
import time

from haystack.utils import Secret
from haystack_integrations.components.embedders.fastembed import FastembedDocumentEmbedder
from haystack_integrations.document_stores.mongodb_atlas import MongoDBAtlasDocumentStore
from pymongo import MongoClient
from pymongo.errors import OperationFailure
from pymongo.operations import SearchIndexModel

from .chunk import EMBED_MODEL, chunk_all

DEFAULT_URI = "mongodb://localhost:27017/?directConnection=true"
DATABASE, COLLECTION = "regime", "passages"
VECTOR_INDEX, TEXT_INDEX = "passages_vector", "passages_text"
DIMENSIONS = 384                                          # what bge-small produces; must match the index

INDEXES = [
    SearchIndexModel(name=VECTOR_INDEX, type="vectorSearch", definition={"fields": [
        {"type": "vector", "path": "embedding", "numDimensions": DIMENSIONS, "similarity": "cosine"}]}),
    # the English analyzer also matches word forms: "liquidation" finds "liquidations"
    SearchIndexModel(name=TEXT_INDEX, type="search", definition={"mappings": {"dynamic": False, "fields": {
        "content": {"type": "string", "analyzer": "lucene.english"}}}}),
]


def mongo_uri() -> str:
    return os.environ.get("MONGO_CONNECTION_STRING", "").strip() or DEFAULT_URI


def document_store(collection: str = COLLECTION) -> MongoDBAtlasDocumentStore:
    return MongoDBAtlasDocumentStore(mongo_connection_string=Secret.from_token(mongo_uri()), database_name=DATABASE,
                                     collection_name=collection, vector_search_index=VECTOR_INDEX, full_text_search_index=TEXT_INDEX)


def fingerprint(passages) -> str:
    h = hashlib.sha256(EMBED_MODEL.encode())
    for d in passages:
        h.update(repr((d.id, d.content, sorted(d.meta.items(), key=lambda kv: kv[0]))).encode())
    return h.hexdigest()


def _searchable(collection) -> tuple[int, int]:
    """How many passages each index can find right now. Indexes fill a few seconds after the data is saved."""
    one = collection.find_one({}, {"embedding": 1})
    if one is None:
        return 0, 0
    try:
        vector = len(list(collection.aggregate([{"$vectorSearch": {"index": VECTOR_INDEX, "path": "embedding", "queryVector": one["embedding"],
                                                                   "exact": True, "limit": 10_000}}, {"$project": {"_id": 1}}])))
        text = list(collection.aggregate([{"$searchMeta": {"index": TEXT_INDEX, "exists": {"path": "content"}, "count": {"type": "total"}}}]))
        return vector, text[0]["count"]["total"] if text else 0
    except OperationFailure:                              # index still being built
        return 0, 0


def build(timeout: float = 180) -> dict:
    """Fill the database if needed and wait until every passage can be found by both searches."""
    passages = chunk_all()
    mark = fingerprint(passages)
    with MongoClient(mongo_uri(), serverSelectionTimeoutMS=30_000) as client:
        db = client[DATABASE]
        collection = db[COLLECTION]
        saved = db["setup"].find_one({"_id": COLLECTION})
        changed = not (saved and saved["fingerprint"] == mark and collection.count_documents({}) == len(passages))
        if changed:
            embedded = FastembedDocumentEmbedder(model=EMBED_MODEL, progress_bar=False).run(documents=passages)["documents"]
            assert all(len(d.embedding) == DIMENSIONS for d in embedded)
            db["setup"].delete_one({"_id": COLLECTION})   # if we stop half way, the next start begins again
            collection.delete_many({})
            collection.insert_many([d.to_dict(flatten=False) for d in embedded])
        existing = {i["name"] for i in collection.list_search_indexes()}
        if missing := [i for i in INDEXES if i.document["name"] not in existing]:
            collection.create_search_indexes(missing)
        deadline = time.monotonic() + timeout
        while (found := _searchable(collection)) != (len(passages), len(passages)):
            if time.monotonic() > deadline:
                raise TimeoutError(f"the search indexes are not ready: {found} of {len(passages)} passages searchable")
            time.sleep(1)
        if changed:
            db["setup"].insert_one({"_id": COLLECTION, "fingerprint": mark, "model": EMBED_MODEL, "passages": len(passages)})
    return {"passages": len(passages), "rebuilt": changed}


if __name__ == "__main__":
    start = time.perf_counter()
    result = build()
    print(f"{result['passages']} passages ready, {'embedded and stored' if result['rebuilt'] else 'already up to date'} "
          f"({time.perf_counter() - start:.1f} s)")

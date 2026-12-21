"""Find the passages that best match a question: by meaning, by keywords, or both (hybrid)."""
from functools import lru_cache

from haystack.components.joiners import DocumentJoiner
from haystack_integrations.components.embedders.fastembed import FastembedTextEmbedder
from haystack_integrations.components.retrievers.mongodb_atlas import (MongoDBAtlasEmbeddingRetriever,
                                                                       MongoDBAtlasFullTextRetriever)

from .chunk import EMBED_MODEL
from .store import document_store

CANDIDATES = 20                 # each search proposes this many passages before they are merged
# bge models suggest this prefix for questions. On the practice set it changed nothing, so the simpler choice is used.
QUERY_PREFIX = ""


@lru_cache(maxsize=4)
def _embedder(prefix: str) -> FastembedTextEmbedder:
    return FastembedTextEmbedder(model=EMBED_MODEL, prefix=prefix, progress_bar=False)


@lru_cache(maxsize=1)
def _retrievers():
    store = document_store()
    return MongoDBAtlasEmbeddingRetriever(document_store=store, top_k=CANDIDATES), MongoDBAtlasFullTextRetriever(document_store=store, top_k=CANDIDATES)


def search(question: str, top_k: int = 5, mode: str = "hybrid", prefix: str = QUERY_PREFIX):
    """Return the top_k passages, best first. mode: "meaning", "keywords" or "hybrid"."""
    by_meaning, by_keywords = _retrievers()
    lists = []
    if mode in ("meaning", "hybrid"):
        vector = _embedder(prefix).run(text=question)["embedding"]
        lists.append(by_meaning.run(query_embedding=vector)["documents"])
    if mode in ("keywords", "hybrid"):
        lists.append(by_keywords.run(query=question)["documents"])
    if len(lists) == 1:
        return lists[0][:top_k]
    return DocumentJoiner(join_mode="reciprocal_rank_fusion", top_k=top_k).run(documents=lists)["documents"]

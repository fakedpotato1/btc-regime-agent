"""Passages must fit the embedding model, stay on one topic, and carry what a citation needs."""
import json
import re

import pytest
from rag.chunk import HEADING, OVERLAP, TARGET, _pack, _paper_sections, chunk_all, count_tokens
from rag.download import REPO, SOURCES


@pytest.fixture(scope="module")
def chunks():
    return chunk_all()


def test_every_document_is_chunked_and_fits_the_model(chunks):
    assert {d.meta["source"] for d in chunks} == {s["id"] for s in SOURCES}
    assert len({d.id for d in chunks}) == len(chunks)
    assert max(count_tokens(d.content) for d in chunks) <= 510                # 512 minus the two special tokens


def test_citation_details(chunks):
    for d in chunks:
        assert d.content.startswith(d.meta["title"])
        if d.meta["kind"] == "paper" and d.meta["source"] != "sec_stop_orders":
            assert 1 <= d.meta["page_from"] <= d.meta["page_to"]


def test_every_frozen_answer_is_whole_in_some_passage(chunks):
    squash = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())
    for q in json.loads((REPO / "tests" / "rag_questions.json").read_text(encoding="utf-8"))["answerable"]:
        for e in q["evidence"]:
            own = [squash(d.content) for d in chunks if d.meta["source"] == e["source"]]
            assert all(any(squash(p) in text for text in own) for p in e["any_of"]), q["id"]


def test_page_is_where_the_sentence_starts():
    pages = [{"page": 4, "text": "2. Results\nFirst finding. Second finding starts here"}, {"page": 5, "text": "and ends here. Third finding."}]
    assert list(_paper_sections(pages)) == [("2. Results", 4, "First finding."), ("2. Results", 4, "Second finding starts here and ends here."),
                                            ("2. Results", 5, "Third finding.")]


def test_long_sections_overlap():
    units = [(1, f"This is sentence number {i} about volatility in the market.") for i in range(100)]
    passages = list(_pack(units))
    assert len(passages) > 2
    for a, b in zip(passages, passages[1:]):
        shared = [u for u in a if u in b]
        assert shared and shared == b[: len(shared)] and sum(count_tokens(t) for _, t in shared) <= OVERLAP
    assert all(sum(count_tokens(t) for _, t in p) <= TARGET + OVERLAP for p in passages)


def test_table_rows_are_not_headings():
    assert HEADING.match("6.1. Value-at-risk results") and HEADING.match("Conclusion")
    assert not HEADING.match("8 gjrGARCH-norm-std 85% 96%")

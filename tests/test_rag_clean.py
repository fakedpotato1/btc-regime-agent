"""Cleaning rules, tested on small made-up pages (no downloads needed)."""
import json
import re

from rag.clean import clean_pages, join_broken_words
from rag.download import REPO, SOURCES

KNOWLEDGE = REPO / "knowledge"

BODY = ["Volatility tends to cluster over time in this market.", "Large moves are often followed by more large moves."]


def paper():
    opening = ["Prices", "Returns", "Trading", "Forecasts", "Losses", "Sizing"]             # real pages start and end differently
    pages = [["Journal of Tests 12", f"{w} are discussed on this page.", *BODY, f"Finding number {i} is explained in this sentence.",
              *BODY, f"{w} will be studied further in later work.", str(i)] for i, w in enumerate(opening, 1)]
    pages[0][1:1] = ["Department of Finance, Example University, Some City", "someone@example.edu"]
    pages[2][3:3] = ["0.12 0.45 0.78 1.02", "BTC", "ETH", "LTC", "XRP"]
    pages[4] += ["A limitation is that our result may not hold in other periods."]
    pages[5][2:2] = ["References", "Smith, J. (2001). Volatility and Bitcoin. Journal of Examples."]
    return pages


def test_junk_goes_and_findings_stay():
    pages, removed = clean_pages(paper())
    text = "\n".join(p["text"] for p in pages)
    for junk in ("Journal of Tests", "Example University", "someone@", "0.12", "XRP", "References", "Smith, J."):
        assert junk not in text
    assert "A limitation is that our result may not hold" in text
    assert all(f"Finding number {i} " in text for i in range(1, 6))
    assert set(removed) == {"header/footer", "front matter", "tables/maths", "back matter"}


def test_page_numbers_are_the_pdf_pages():
    pages, _ = clean_pages(paper())
    assert all(f"Finding number {p['page']} " in p["text"] for p in pages if p["page"] < 6)


def test_words_split_across_lines_are_rejoined():
    text = ["A port\ufffe\r\nfolio rule. A volatility-managed rule. The volatility\ufffe\r\nmanaged version."]
    assert join_broken_words(text) == ["A portfolio rule. A volatility-managed rule. The volatility-managed version."]


def test_every_source_has_what_a_citation_needs():
    assert len({s["id"] for s in SOURCES}) == len(SOURCES) == 15
    assert all(s[k] for s in SOURCES for k in ("title", "authors", "year", "licence"))
    assert all(s["link"] for s in SOURCES if s["kind"] != "own")


def document_text(source):
    if source["kind"] == "paper":
        return " ".join(p["text"] for p in json.loads((KNOWLEDGE / "papers" / f"{source['id']}.json").read_text(encoding="utf-8"))["pages"])
    folder = KNOWLEDGE / "summaries" if source["kind"] == "summary" else KNOWLEDGE
    return (folder / f"{source['id']}.md").read_text(encoding="utf-8")


def test_only_shareable_papers_are_in_the_repo():
    shipped = {p.stem for p in (KNOWLEDGE / "papers").glob("*.json")}
    assert shipped == {s["id"] for s in SOURCES if s["kind"] == "paper"}
    assert all(s["licence"].startswith(("CC BY", "US government")) for s in SOURCES if s["kind"] == "paper")


def test_every_frozen_answer_is_in_its_document():
    squash = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())
    texts = {s["id"]: squash(document_text(s)) for s in SOURCES}
    questions = json.loads((REPO / "tests" / "rag_questions.json").read_text(encoding="utf-8"))
    for q in questions["answerable"]:
        for e in q["evidence"]:
            assert all(squash(phrase) in texts[e["source"]] for phrase in e["any_of"]), q["id"]

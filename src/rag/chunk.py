"""Cut the 15 documents into passages that can be searched, cited and read on their own.

  * A passage never crosses a section heading, so it stays on one topic.
  * Long sections are cut between sentences at about 400 tokens. The next passage repeats the last
    sentence or two (about 50 tokens), so an idea that straddles the cut is whole in one of them.
  * Each passage starts with its document title and section, because "It may not be executed" means
    little without them. The embedding model reads at most 512 tokens, and longer text would be cut off.
"""
import json
import re
from functools import lru_cache

from haystack import Document
from tokenizers import Tokenizer

from .download import REPO, SOURCES

KNOWLEDGE = REPO / "knowledge"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
TARGET, OVERLAP, SMALL = 400, 50, 60          # tokens
HEADING = re.compile(r"^(?:\d(?:\.\d{1,2}){0,3}\.?\s+[A-Z][^.!?=]{2,80}|(?i:Abstract|Introduction|Literature review|Data|"
                     r"Methodology|(?:Empirical )?(?:results|findings|analysis)(?: and discussion)?|Discussion|Limitations|Conclusions?))$")
NOT_HEADING = re.compile(r", (and go|we|then|if) ")                      # numbered steps inside a paragraph
SENTENCE = re.compile(r"(?<=[.!?])(?<!et al\.)(?<!e\.g\.)(?<!i\.e\.)(?<!Fig\.)(?<!Eq\.)(?<!vs\.)\s+(?=[\"“(A-Z])")


@lru_cache(maxsize=1)
def _tokenizer() -> Tokenizer:
    return Tokenizer.from_pretrained(EMBED_MODEL)


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


def _markdown_sections(text: str):
    """(section, page, unit) with one unit per line, so tables and lists stay intact."""
    section = ""
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
        elif line.strip() and not line.startswith("# ") and not re.fullmatch(r"\|[-| ]+\|", line):
            yield section, None, line.strip()


def _paper_sections(pages: list[dict]):
    """(section, page, unit) with one unit per sentence. A sentence belongs to the page it starts on."""
    section, buffer, starts = "", "", []

    def flush():
        position = 0
        for sentence in SENTENCE.split(buffer):
            page = next((p for at, p in reversed(starts) if at <= position), starts[0][1] if starts else None)
            if sentence.strip():
                yield section, page, sentence.strip()
            position += len(sentence) + 1

    for page in pages:
        for line in page["text"].splitlines():
            if page["page"] is None:                                     # web page: short lines without digits or a full stop
                heading = len(line.split()) <= 5 and not re.search(r"\d|[.:]$", line)
            else:
                heading = HEADING.match(line) and not NOT_HEADING.search(line)
            if heading:
                yield from flush()
                section, buffer, starts = line.strip(), "", []
            else:
                starts.append((len(buffer), page["page"]))
                buffer += line.strip() + " "
    yield from flush()


def _split_long(units):
    """Text around formulas can look like one endless sentence. Cut it by words so nothing exceeds the model's limit."""
    for page, text in units:
        words, piece = text.split(), []
        if count_tokens(text) <= TARGET:
            yield page, text
            continue
        for word in words:
            piece.append(word)
            if count_tokens(" ".join(piece)) >= TARGET // 2:
                yield page, " ".join(piece)
                piece = []
        if piece:
            yield page, " ".join(piece)


def _pack(units):
    """Group units of one section into passages of about TARGET tokens."""
    passage, size = [], 0
    for page, text in _split_long(units):
        n = count_tokens(text)
        if passage and size + n > TARGET:
            yield passage
            keep, kept = [], 0
            for unit in reversed(passage):
                m = count_tokens(unit[1])
                if kept + m > OVERLAP:
                    break
                keep.insert(0, unit)
                kept += m
            passage, size = keep, kept
        passage.append((page, text))
        size += n
    if passage:
        yield passage


def chunk_source(source: dict) -> list[Document]:
    if source["kind"] == "paper":
        units = _paper_sections(json.loads((KNOWLEDGE / "papers" / f"{source['id']}.json").read_text(encoding="utf-8"))["pages"])
        glue = " "
    else:
        folder = KNOWLEDGE / "summaries" if source["kind"] == "summary" else KNOWLEDGE
        units = _markdown_sections((folder / f"{source['id']}.md").read_text(encoding="utf-8"))
        glue = "\n"
    sections: list[tuple[str, list]] = []
    for section, page, text in units:
        if not sections or sections[-1][0] != section:
            sections.append((section, []))
        sections[-1][1].append((page, text))

    out = []
    for section, content in sections:
        for passage in _pack(content):
            body = glue.join(text for _, text in passage)
            if count_tokens(body) < SMALL and (source["kind"] == "paper" or not section):     # captions, title notes
                continue
            pages = [p for p, _ in passage if p is not None]
            title = source["title"] + (f" | {section}" if section else "")
            meta = {k: source[k] for k in ("title", "authors", "year", "link", "kind")}
            meta |= {"source": source["id"], "section": section,
                     "page_from": min(pages, default=None), "page_to": max(pages, default=None)}
            out.append(Document(id=f"{source['id']}-{len(out) + 1:03}", content=f"{title}\n{body}", meta=meta))
    return out


def chunk_all() -> list[Document]:
    return [d for s in SOURCES for d in chunk_source(s)]

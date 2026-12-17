"""Maintainer step 2: original -> clean text per page in knowledge/papers, with page numbers for citations.

The same rules run on every paper. They remove TYPES of text, never hand-picked passages:
  header/footer   lines repeated at the top or bottom of many pages, and lone page numbers
  back matter     everything from the first references / acknowledgements / appendix heading after the main text
  front matter    e-mails, copyright and ISSN lines, JEL codes, thank-you notes
  tables/maths    lines that are mostly numbers or symbols, and runs of very short lines (chart labels, table cells)
Limitations, conclusions and results that disagree with our own are kept like any other text.
"""
import json
import re
import unicodedata
from collections import Counter

import pypdfium2 as pdfium
import trafilatura

from .download import REPO, SOURCES, raw_file

PAPERS = REPO / "knowledge" / "papers"               # only papers whose licence lets us share them
BACK = re.compile(r"(?i)^(\d+\.?\s*)?(references|bibliography|literature cited|acknowledge?ments?|author contributions|"
                  r"declarations|(internet )?appendix( [a-z])?|appendices)[.:]?$")
FRONT = re.compile(r"(?i)\S+@\S+\.\w+|all rights reserved|\bISSN\b|\bISBN\b|\bJEL\b|creativecommons\.org|^arxiv:\d|"
                   r"corresponding author|e-?mail address|^received .*(accepted|revised)|available online|journal homepage|"
                   r"^(article history|article info)|^(received|revised|accepted) \d|contents lists available|"
                   r"^[^.]*\b(university|college|school|department|institute) (of|&|and)\b[^.]*$|^[^.]*\buniversity,[^.]*$")
THANKS = re.compile(r"(?i)\b(we|i|author) (also )?(thank|are grateful|am grateful|gratefully acknowledge)|gratefully acknowledges?")


def read_pages(path) -> list[list[str]]:
    pdf = pdfium.PdfDocument(path)
    texts = [unicodedata.normalize("NFKC", pdf[i].get_textpage().get_text_range()) for i in range(len(pdf))]
    return [[re.sub(r"\s+", " ", line).strip() for line in t.splitlines()] for t in join_broken_words(texts)]


def join_broken_words(texts: list[str]) -> list[str]:
    """Rejoin words split across lines (the PDF reader marks the break). "port|folio" becomes "portfolio", but
    "volatility|managed" keeps its hyphen when the paper writes "volatility-managed" at least as often elsewhere."""
    whole = " ".join(texts).lower()

    def join(m):
        left, right = m.group(1), m.group(2)
        hyphen = whole.count(f"{left}-{right}".lower())
        return f"{left}-{right}" if hyphen and hyphen >= whole.count((left + right).lower()) else left + right

    return [re.sub("[\ufffe\u0002\u00ad]\\s*", "", re.sub("(\\w+)[\ufffe\u0002\u00ad]\\s*(\\w+)", join, t)) for t in texts]


def _mask(line: str) -> str:
    return re.sub(r"\d+", "#", line)


def _is_debris(line: str, previous_kept: bool) -> bool:
    letters = sum(ch.isalpha() for ch in line)
    if not re.search(r"[A-Za-z]{3,}", line) or letters < 0.5 * len(line.replace(" ", "")):
        return not (previous_kept and line.endswith(".") and re.search(r"[a-z]{2}", line))   # keep a sentence's last bit
    return False


def clean_pages(pages: list[list[str]]) -> tuple[list[dict], Counter]:
    """Return [{page, text}] and how many words each rule removed."""
    removed = Counter()
    edge = Counter(_mask(x) for lines in pages for x in {*[y for y in lines if y][:3], *[y for y in lines if y][-3:]})
    repeated = {x for x, n in edge.items() if n >= max(3, 0.2 * len(pages))}

    def drop(reason, line):
        removed[reason] += len(line.split())

    out, ended = [], False
    for number, lines in enumerate(pages, 1):
        kept, thanks = [], 0
        nonempty = [x for x in lines if x]
        for i, line in enumerate(nonempty):
            at_edge = i < 3 or i >= len(nonempty) - 3
            if not ended and number > 0.4 * len(pages) and BACK.match(line):
                ended = True
            if ended:
                drop("back matter", line)
            elif (at_edge and _mask(line) in repeated) or re.fullmatch(r"[-– ]*\d{1,4}[-– ]*", line):
                drop("header/footer", line)
            elif number <= 3 and (thanks or THANKS.search(line)):
                thanks = 0 if line.endswith(".") or thanks >= 12 else thanks + 1
                drop("front matter", line)
            elif number <= 3 and FRONT.search(line):
                drop("front matter", line)
            elif _is_debris(line, bool(kept)):
                drop("tables/maths", line)
            else:
                kept.append(line)
        final, run = [], []
        for line in kept + [None]:                                        # runs of 4+ very short lines are cells or labels
            if line is not None and len(line.split()) <= 3:
                run.append(line)
                continue
            if len(run) >= 4:
                for x in run:
                    drop("tables/maths", x)
            else:
                final += run
            run = []
            if line is not None:
                final.append(line)
        if final:
            out.append({"page": number, "text": "\n".join(final)})
    return out, removed


def read_html(path) -> list[dict]:
    """A web page has no page numbers, so its text is stored as one page with page = null."""
    text = trafilatura.extract(path.read_text(encoding="utf-8", errors="replace"), include_links=False)
    return [{"page": None, "text": unicodedata.normalize("NFKC", text)}]


def clean_all() -> dict[str, Counter]:
    PAPERS.mkdir(parents=True, exist_ok=True)
    report = {}
    for s in SOURCES:
        if s["kind"] != "paper" or not (path := raw_file(s)).exists():
            continue
        pages, removed = (read_html(path), Counter()) if path.suffix == ".html" else clean_pages(read_pages(path))
        paper = {k: s[k] for k in ("id", "title", "authors", "year", "link", "licence")}
        paper["changes"] = "Text extracted from the original; headers, references, appendices, tables and formulas removed."
        paper["pages"] = pages
        (PAPERS / f"{s['id']}.json").write_text(json.dumps(paper, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        report[s["id"]] = Counter(kept=sum(len(p["text"].split()) for p in pages), pages=len(pages), **removed)
    return report


if __name__ == "__main__":
    cols = ["kept", "header/footer", "back matter", "front matter", "tables/maths"]
    print(f"{'words':32}" + "".join(f"{c:>15}" for c in cols))
    for name, r in clean_all().items():
        print(f"{name:32}" + "".join(f"{r[c]:>15,}" for c in cols))

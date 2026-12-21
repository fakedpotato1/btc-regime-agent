"""Run the 15 frozen questions ONCE and save everything (plan section 8; pass mark fixed before the run).

Search pass: for 10+ of the 12 answerable questions, every evidence group has a passage in the top 5.
Citations: every cited passage must be one of the 5 retrieved (checked again here, on top of answer.py).
Refusals: all 3 trick questions answered "not found".
A question that gets no answer only because every model was busy is run again once; that is recorded.
"""
import json
import re
import sys
import time
from datetime import datetime, timezone

from assistant.llm import make_llm

from .answer import BUSY, answer
from .download import REPO
from .search import search

QUESTIONS = REPO / "tests" / "rag_questions.json"
RESULTS = REPO / "docs" / "rag_test_results.json"
PAUSE = 13                           # seconds between questions, to stay under 5 requests a minute


def squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def evidence_found(question: dict, passages) -> bool:
    return all(any(d.meta["source"] == e["source"] and any(squash(p) in squash(d.content) for p in e["any_of"]) for d in passages)
               for e in question["evidence"])


def run() -> dict:
    frozen = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    llm, rows = make_llm(), []
    for q in frozen["answerable"] + frozen["refuse"]:
        passages = search(q["question"])
        out = answer(q["question"], llm=llm, passages=passages)
        reruns = 0
        if out["answer"] == BUSY:
            time.sleep(60)
            out, reruns = answer(q["question"], llm=llm, passages=passages), 1
        retrieved = {d.id for d in passages}
        row = {"id": q["id"], "question": q["question"], "type": "answerable" if "evidence" in q else "refuse",
               "retrieved": [d.id for d in passages], "model": out.get("model"), "reruns": reruns,
               "found": out["found"], "answer": out["answer"], "sources": out["sources"],
               "citations_real": all(s["passage_id"] in retrieved for s in out["sources"])}
        if "evidence" in q:
            row["expected"], row["evidence_in_top5"] = q["expected"], evidence_found(q, passages)
        rows.append(row)
        print(f"Q{q['id']:>2} {row['model']} found={row['found']} evidence={row.get('evidence_in_top5', '-')}", flush=True)
        time.sleep(PAUSE)
    answerable = [r for r in rows if r["type"] == "answerable"]
    summary = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "search_hits": sum(r["evidence_in_top5"] for r in answerable), "search_pass": sum(r["evidence_in_top5"] for r in answerable) >= 10,
               "all_citations_real": all(r["citations_real"] for r in rows),
               "refused": sum(not r["found"] for r in rows if r["type"] == "refuse"),
               "answered": sum(r["found"] for r in answerable), "models": sorted({str(r["model"]) for r in rows})}
    summary["pass"] = summary["search_pass"] and summary["all_citations_real"] and summary["refused"] == 3
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    if RESULTS.exists():
        sys.exit(f"{RESULTS.name} already exists: the frozen test is run once. Delete it only to repeat the run on purpose.")
    result = run()
    RESULTS.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result["summary"], indent=1))

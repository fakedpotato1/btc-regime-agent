"""Answer a question from the retrieved passages only, with numbered citations that code can check.

Gemini returns JSON: {"found": bool, "answer": "... [1] ... [3]", "cited": [1, 3]}. The answer is accepted only if
  * every [n] in the text is one of the passages it was given, and is listed in "cited", and the reverse;
  * every number in the answer appears in a cited passage (a guard against invented figures).
Otherwise Gemini is told what was wrong and tries once more. If that also fails, no answer is shown.
"""
import json
import re

from haystack.dataclasses import ChatMessage
from pydantic import BaseModel, ValidationError

from .search import search

NOT_FOUND = "I could not find this in the documents I have, so I cannot answer it reliably."
BUSY = "The language model is busy or over its free daily limit right now. Please try again in a few minutes."
FAILED = "I could not produce a reliable answer with sources this time. Please try again or rephrase the question."

INSTRUCTIONS = """You answer questions about Bitcoin trading risk using ONLY the numbered passages below.

Rules:
- Start with a direct answer to the question in the first sentence, using the passage that addresses it most directly.
  Then add supporting detail. Do not answer a side issue instead of the question.
- General guidance answers a general question even if it was written for another market (for example stocks):
  use it, and say which market it was written for. Answer "not found" only if no passage addresses the question.
- Use only facts stated in the passages. Do not add facts from your own knowledge.
- After every sentence that uses a passage, put its number in square brackets, e.g. [2]. Cite only passages you used.
- Copy any number exactly as it appears in a passage. Never calculate or estimate new numbers.
- If the passages do not answer the question, set "found" to false and leave "answer" empty. Do not guess.
- Each passage is labelled "published paper", "our summary" or "this project's own document". Name sources by that label:
  a published paper by its authors; "our summary of <paper>" ONLY for passages labelled "our summary";
  "this project's notes" for this project's own documents.
- If passages disagree, say so and cite both.
- Do not give personal financial advice. Write 2 to 5 plain-English sentences.

Reply as JSON with keys: found (true/false), answer (text with citations), cited (list of passage numbers)."""


class Reply(BaseModel):
    found: bool
    answer: str
    cited: list[int]


def _label(i: int, doc) -> str:
    m = doc.meta
    kind = {"summary": "our summary", "own": "this project's own document"}.get(m["kind"], "published paper")
    page = f", page {m['page_from']}" if m.get("page_from") else ""
    return f"[{i}] ({kind}) {m['title']}, {m['authors']} ({m['year']}){page}\n{doc.content}"


def _marks(text: str) -> set[int]:
    """Citation numbers, written as [1], [1, 3] or [1][3]."""
    return {int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text) for n in re.findall(r"\d+", group)}


def _numbers(text: str) -> set[str]:
    text = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", " ", text)
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def check(reply: Reply, passages) -> str | None:
    """Return what is wrong with the reply, or None if it can be shown."""
    if not reply.found:
        return None
    if not reply.answer.strip():
        return '"found" is true but the answer is empty.'
    marks = _marks(reply.answer)
    allowed = set(range(1, len(passages) + 1))
    if not marks:
        return "The answer has no [n] citations."
    if not marks <= allowed:
        return f"Citations {sorted(marks - allowed)} do not exist; use only 1 to {len(passages)}."
    if marks != set(reply.cited):
        return f'"cited" must list exactly the numbers used in the text: {sorted(marks)}.'
    source_numbers = _numbers(" ".join(passages[i - 1].content for i in marks))
    if invented := sorted(_numbers(reply.answer) - source_numbers):
        return f"These numbers are not in the cited passages: {invented}. Use only numbers written in them."
    return None


def _sources(reply: Reply, passages) -> list[dict]:
    out = []
    for i in sorted(set(reply.cited)):
        m = passages[i - 1].meta
        out.append({"n": i, "title": m["title"], "authors": m["authors"], "year": m["year"], "kind": m["kind"],
                    "section": m["section"], "page": m["page_from"], "link": m["link"], "passage_id": passages[i - 1].id})
    return out


def answer(question: str, llm=None, passages=None) -> dict:
    if llm is None:
        from assistant.llm import make_llm
        llm = make_llm()
    passages = search(question) if passages is None else passages
    context = "\n\n".join(_label(i, d) for i, d in enumerate(passages, 1))
    messages = [ChatMessage.from_system(INSTRUCTIONS), ChatMessage.from_user(f"Passages:\n\n{context}\n\nQuestion: {question}")]
    problem, model = "no reply", None
    for _ in range(2):
        try:
            result = llm.run(messages=messages, generation_kwargs={"response_format": Reply})
        except RuntimeError:                                  # every model in the list failed (quota, overload, outage)
            return {"found": False, "answer": BUSY, "sources": [], "retrieved": [d.id for d in passages], "problem": "llm unavailable",
                    "model": None}
        text, model = result["replies"][0].text or "", result["replies"][0].meta.get("model")
        try:
            reply = Reply.model_validate(json.loads(text))
            problem = check(reply, passages)
        except (json.JSONDecodeError, ValidationError) as e:
            problem = f"The reply was not valid JSON with keys found, answer and cited ({type(e).__name__})."
        if problem is None:
            if not reply.found:
                return {"found": False, "answer": NOT_FOUND, "sources": [], "retrieved": [d.id for d in passages], "model": model}
            return {"found": True, "answer": reply.answer, "sources": _sources(reply, passages), "retrieved": [d.id for d in passages],
                    "model": model}
        messages += [ChatMessage.from_assistant(text), ChatMessage.from_user(f"That reply cannot be shown: {problem} Please correct it.")]
    return {"found": False, "answer": FAILED, "sources": [], "retrieved": [d.id for d in passages], "problem": problem, "model": model}

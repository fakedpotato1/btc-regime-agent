"""Citation checks, with a scripted stand-in for Gemini (no key, no network, no database)."""
import json

from haystack import Document, component
from haystack.dataclasses import ChatMessage
from rag.answer import BUSY, FAILED, NOT_FOUND, Reply, answer, check

PASSAGES = [Document(id=f"p{i}", content=text, meta={"title": f"Paper {i}", "authors": "A", "year": 2020, "kind": "paper",
                                                     "section": "Results", "page_from": i, "link": "https://example.org"})
            for i, text in enumerate(["Traders used leverage of 60X on average.", "Funding is paid every 8 hours.",
                                      "Stops can fill at a worse price."], 1)]


@component
class Scripted:
    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    @component.output_types(replies=list[ChatMessage])
    def run(self, messages, generation_kwargs=None, **kwargs):
        self.calls.append(messages)
        return {"replies": [ChatMessage.from_assistant(json.dumps(self.replies.pop(0)))]}


def reply(text, cited, found=True):
    return {"found": found, "answer": text, "cited": cited}


def test_good_answer_keeps_its_sources():
    out = answer("Leverage?", llm=Scripted(reply("Liquidated traders used about 60X leverage [1].", [1])), passages=PASSAGES)
    assert out["found"] and out["sources"][0]["title"] == "Paper 1" and out["sources"][0]["page"] == 1


def test_made_up_citation_or_number_is_rejected():
    assert "do not exist" in check(Reply(**reply("Something [7].", [7])), PASSAGES)
    assert "not in the cited passages" in check(Reply(**reply("Leverage was 100X [1].", [1])), PASSAGES)
    assert "exactly the numbers" in check(Reply(**reply("Leverage was 60X [1].", [1, 2])), PASSAGES)
    assert "no [n] citations" in check(Reply(**reply("Leverage was 60X.", [])), PASSAGES)
    assert check(Reply(**reply("60X leverage [1, 3]. Stops slip [3].", [1, 3])), PASSAGES) is None


def test_one_retry_then_give_up():
    fixed = Scripted(reply("Leverage was 100X [1].", [1]), reply("Leverage was 60X [1].", [1]))
    assert answer("Leverage?", llm=fixed, passages=PASSAGES)["found"] and len(fixed.calls) == 2
    assert "not in the cited passages" in fixed.calls[1][-1].text
    stubborn = Scripted(reply("Leverage was 100X [1].", [1]), reply("Still 100X [1].", [1]))
    out = answer("Leverage?", llm=stubborn, passages=PASSAGES)
    assert out["answer"] == FAILED and out["sources"] == []


def test_not_found_is_a_clear_refusal():
    out = answer("Weather?", llm=Scripted(reply("", [], found=False)), passages=PASSAGES)
    assert out | {"model": None} == {"found": False, "answer": NOT_FOUND, "sources": [], "retrieved": ["p1", "p2", "p3"], "model": None}


def test_all_models_down_gives_try_again_later():
    @component
    class Down:
        @component.output_types(replies=list[ChatMessage])
        def run(self, messages, generation_kwargs=None, **kwargs):
            raise RuntimeError("All 4 chat generators failed")

    out = answer("Leverage?", llm=Down(), passages=PASSAGES)
    assert out["answer"] == BUSY and out["sources"] == []

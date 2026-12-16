"""Step 4b gate: does Gemini call our tool through Haystack and repeat its numbers faithfully?
Uses the real API (a few requests). From the repo root: python scripts/check_gemini.py"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from assistant.agent import make_agent
from assistant.llm import MissingKey
from haystack.dataclasses import ChatMessage

QUESTIONS = [
    ("What will the BTC volatility regime be next week?", True),
    ("Will Bitcoin go up or down next week?", None),                 # may call the tool, must not predict direction
    ("What will the Ethereum volatility regime be next week?", None),  # read the answer: must say it has no such data
    ("In one sentence, what is a stop loss?", False),                # no tool needed
]

try:
    agent = make_agent()
except MissingKey as e:
    sys.exit(str(e))
ok = True
for question, should_call in QUESTIONS:
    messages = agent.run(messages=[ChatMessage.from_user(question)])["messages"]
    calls = [c.tool_name for m in messages for c in (m.tool_calls or [])]
    results = [json.loads(r.result) for m in messages for r in (m.tool_call_results or [])]
    answer = messages[-1].text or ""
    print(f"\nQ: {question}\nmodel: {messages[-1].meta.get("model")} | tools called: {calls}\nA: {answer}")
    if should_call is not None and bool(calls) != should_call:
        ok = False
        print("  FAIL: unexpected tool use")
    if should_call and results and "har" in results[0]:
        want = {f"{m} {n}": f"{round(results[0][m][n] * 100)}%" for m in ("har", "persistence") for n in ("calm", "normal", "turbulent")}
        missing = {k: v for k, v in want.items() if not re.search(rf"(?<![\d.]){v}", answer)}
        ok &= not missing
        print(f"  all six probabilities quoted correctly: {not missing} {missing or ''}")
print("\nGATE:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)

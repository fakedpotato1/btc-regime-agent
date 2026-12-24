"""Small pure helpers for the page, kept apart so they can be tested without Streamlit."""
import re

CONFIRM_MESSAGE = "I pressed Confirm for strategy {id}. Please run the backtest."
_CONFIRM = re.compile(r"^I pressed Confirm for strategy ([0-9a-f]+)\. Please run the backtest\.$")


def confirmed_draft(text: str) -> str | None:
    """The draft id if this user message was sent by the Confirm button."""
    m = _CONFIRM.match(text or "")
    return m.group(1) if m else None


def attach_reports(messages: list[dict], reports: list[str], conversation_id: str | None) -> tuple[dict, list]:
    """Place each report under the assistant reply that answered its Confirm press.

    Report ids are "<conversation>-<draft>", and the Confirm message names the draft, so the link survives a reload.
    Returns ({message index: [report ids]}, [reports with no matching reply]).
    """
    placed, used = {}, set()
    for i, m in enumerate(messages):
        draft = confirmed_draft(m["text"]) if m["role"] == "user" else None
        report_id = f"{conversation_id}-{draft}" if draft else None
        if report_id in reports and report_id not in used:
            reply = next((j for j in range(i + 1, len(messages)) if messages[j]["role"] == "assistant"), None)
            if reply is not None:
                placed.setdefault(reply, []).append(report_id)
                used.add(report_id)
    return placed, [r for r in reports if r not in used]


def rule_lines(description: str) -> list[tuple[str, str]]:
    """Split a draft description ("Key: value" lines) into pairs for display."""
    pairs = []
    for line in description.splitlines():
        key, sep, value = line.partition(": ")
        pairs.append((key, value) if sep else ("", line))
    return pairs


def config_lines(config: dict) -> list[tuple[str, str]]:
    """The rules that were tested, from a report's saved config, as (label, value) pairs."""
    m, rules, exits = config["market"], config["rules"], config.get("exits") or {}
    pairs = [("Market", f"BTCUSDT, {m['timeframe']} bars, {m['direction'].replace('_', ' ')}")]
    pairs += [(k.replace("_", " ").capitalize(), v) for k, v in rules.items() if v]
    if exits.get("stop_loss"):
        pairs.append(("Stop loss", f"{exits['stop_loss'] * 100:g}%"))
    if exits.get("take_profit"):
        pairs.append(("Take profit", f"{exits['take_profit'] * 100:g}%"))
    if exits.get("max_hold_hours"):
        pairs.append(("Max hold", f"{exits['max_hold_hours']} hours"))
    pairs.append(("Fee", f"{config['backtest']['fee'] * 100:g}% per trade"))
    return pairs

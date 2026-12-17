"""The strategy cookbook must match what the backtest engine really accepts."""
import re

from backtest.data import REPO
from backtest.rules import FUNCTIONS, PRICE_NAMES, parse_rule

COOKBOOK = (REPO / "knowledge" / "strategy_cookbook.md").read_text(encoding="utf-8")


def section(title):
    return COOKBOOK.split(f"## {title}\n")[1].split("\n## ")[0]


def test_cookbook_lists_exactly_the_available_indicators():
    table = section("Indicators you can use").split("`x` can be")[0]
    assert set(re.findall(r"(\w+)\(", "".join(re.findall(r"`[^`]+`", table)))) == set(FUNCTIONS)
    assert all(f"`{p}`" in table for p in PRICE_NAMES)


def test_cookbook_example_rules_are_valid():
    rules = re.findall(r"^- .*?: `([^`]+)`$", section("How to combine indicators into rules"), re.M)
    assert len(rules) == 4
    for rule in rules:
        parse_rule(rule)

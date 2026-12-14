"""Regime-aware backtester: TOML rule configs -> deterministic backtests."""
from .config import BacktestConfig, load_config
from .rules import Rule, RuleError, grammar_help, parse_rule

__all__ = ["BacktestConfig", "load_config", "Rule", "RuleError", "grammar_help", "parse_rule"]

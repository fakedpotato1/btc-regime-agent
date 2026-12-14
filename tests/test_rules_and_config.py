"""C1 tests: the rule language is safe, backward-looking and correct; configs validate."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from backtest import BacktestConfig, RuleError, load_config, parse_rule
from backtest import indicators as ind

STRATEGIES = Path(__file__).resolve().parents[1] / "strategies"


@pytest.fixture
def bars():
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 300))))
    idx = pd.date_range("2023-01-01", periods=300, freq="D", tz="UTC")
    df = pd.DataFrame({"open": close.shift(1).fillna(100).values, "close": close.values}, index=idx)
    df["high"] = df[["open", "close"]].max(axis=1) * 1.01
    df["low"] = df[["open", "close"]].min(axis=1) * 0.99
    df["volume"] = 1.0
    return df


# ---------- 1. Forbidden expressions are rejected before anything runs ----------
@pytest.mark.parametrize("text", [
    "__import__('os').system('echo hi')",     # import via builtin
    "close.shift(-1) > close",                # attribute access / look-ahead
    "close[5] > close",                       # subscript
    "eval('1') > 0",                          # unknown function
    "foo > 1",                                # unknown name
    "(lambda: 1)() > 0",                      # lambda
    "close == 100",                           # equality not allowed
    "prev(close, 0) > close",                 # prev must look back at least 1 bar
    "prev(close, -1) > close",                # negative lag = future
    "ema(close, 2.5) > close",                # periods must be whole numbers
    "ema(close, n=20) > close",               # keywords not allowed
    "ema(close, 20)",                         # a number, not a condition
    "macd_line(close, 26, 12) > 0",           # fast must be < slow
    "close >",                                # syntax error
    "x" * 600,                                # too long
])
def test_forbidden_rules_rejected(text):
    with pytest.raises(RuleError):
        parse_rule(text)


def test_error_message_is_actionable():
    with pytest.raises(RuleError, match="unknown function 'bollinger'.*Allowed:"):
        parse_rule("bollinger(close, 20) > close")


# ---------- 2. Valid expressions evaluate to the right values ----------
def test_rule_matches_direct_pandas(bars):
    got = parse_rule("ema(close, 20) > ema(close, 50) and rsi(close, 14) < 70").evaluate(bars)
    want = (ind.ema(bars.close, 20) > ind.ema(bars.close, 50)) & (ind.rsi(bars.close, 14) < 70)
    pd.testing.assert_series_equal(got, want.astype(bool), check_names=False)


def test_chained_comparison_arithmetic_and_not(bars):
    got = parse_rule("not (30 < rsi(close, 14) < 70) or close > 1.02 * sma(close, 10) - 0").evaluate(bars)
    r = ind.rsi(bars.close, 14)
    want = ~((30 < r) & (r < 70)) | (bars.close > 1.02 * ind.sma(bars.close, 10))
    pd.testing.assert_series_equal(got, want.astype(bool), check_names=False)


def test_constant_rule_and_warmup(bars):
    assert parse_rule("true").evaluate(bars).all()
    assert not parse_rule("false").evaluate(bars).any()
    warm = parse_rule("close > ema(close, 50)").evaluate(bars)
    assert not warm.iloc[:49].any()               # NaN warm-up -> False -> flat


def test_macd_parts_are_consistent(bars):
    line, sig, hist = (ind.macd_line(bars.close, 12, 26), ind.macd_signal(bars.close, 12, 26, 9),
                       ind.macd_hist(bars.close, 12, 26, 9))
    pd.testing.assert_series_equal(hist, line - sig)
    assert parse_rule("crosses_above(macd_line(close, 12, 26), macd_signal(close, 12, 26, 9))").evaluate(bars).any()


def test_rsi_hand_check():
    # 15 prices, 14 changes: 10 up moves of +1 and 4 down moves of -1 -> first RSI = 100 - 100/(1 + 10/4)
    x = pd.Series([10, 11, 12, 13, 12, 13, 14, 15, 14, 15, 16, 17, 16, 17, 16], dtype=float)
    assert ind.rsi(x, 14).iloc[14] == pytest.approx(100 - 100 / (1 + 10 / 4))


# ---------- 3. No look-ahead: changing the future never changes the past ----------
ALL_FUNCTION_RULES = [
    "ema(close, 10) > sma(close, 20)",
    "rsi(close, 14) < 50",
    "atr(14) > 0.02 * close",
    "close > prev(highest(high, 20), 1)",
    "close < prev(lowest(low, 20), 1)",
    "macd_hist(close, 12, 26, 9) > 0",
    "crosses_below(macd_line(close, 12, 26), macd_signal(close, 12, 26, 9))",
    "crosses_above(close, ema(close, 30))",
    "volume > 0 and open < close",
]


@pytest.mark.parametrize("text", ALL_FUNCTION_RULES)
def test_no_lookahead(bars, text):
    rule, cut = parse_rule(text), 200
    base = rule.evaluate(bars)
    shocked = bars.copy()
    shocked.iloc[cut:, :4] *= 1.5                 # rewrite the future
    pd.testing.assert_series_equal(rule.evaluate(shocked).iloc[:cut], base.iloc[:cut])


# ---------- 4. Configs ----------
@pytest.mark.parametrize("path", sorted(STRATEGIES.glob("*.toml")), ids=lambda p: p.stem)
def test_shipped_strategies_load(path):
    cfg = load_config(path)
    assert len(cfg.config_hash()) == 16


def _cfg(**over):
    base = {"meta": {"name": "t"}, "rules": {"long_entry": "close > ema(close, 20)",
                                            "short_entry": "close < ema(close, 20)"},
            "backtest": {"start": "2023-01-01", "end": "2024-12-24"}}
    for k, v in over.items():
        base[k] = {**base.get(k, {}), **v}
    return base


def test_hash_is_stable_and_sensitive():
    a, b = BacktestConfig.model_validate(_cfg()), BacktestConfig.model_validate(_cfg())
    c = BacktestConfig.model_validate(_cfg(backtest={"fee": 0.001}))
    assert a.config_hash() == b.config_hash() != c.config_hash()


@pytest.mark.parametrize("over, msg", [
    ({"rules": {"long_entry": "close.shift(-1) > close"}}, "unknown function"),
    ({"market": {"direction": "long_only"}, "rules": {"long_entry": None}}, "needs rules.long_entry"),
    ({"backtest": {"start": "2025-01-01", "end": "2024-01-01"}}, "before"),
    ({"backtest": {"start": "2019-01-01"}}, "within"),
    ({"sizing": {"rule": "D"}, "backtest": {"start": "2022-01-01"}}, "out-of-sample"),
    ({"sizing": {"rule": "B", "model": "oracle"}}, "oracle"),
    ({"exits": {"stop_loss": 6}}, "less than 1"),
    ({"market": {"timeframe": "15m"}}, "1h"),
    ({"surprise": {"x": 1}}, "Extra inputs"),
])
def test_bad_configs_rejected(over, msg):
    with pytest.raises(ValidationError, match=msg):
        BacktestConfig.model_validate(_cfg(**over))

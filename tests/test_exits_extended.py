"""Later additions: shrinking take profit, maximum holding time, new rule functions."""
import numpy as np
import pandas as pd
import pytest

from backtest import parse_rule
from backtest.engine import run_backtest
from test_engine import cfg

FIRE = "close > 100.4 and prev(close, 1) <= 100.4"          # true once, at the 23:00 bar before the start


def path(closes, start="2023-01-02"):
    """Flat at 100 for a warm-up, one bar at 100.5 (the signal), then the given hourly closes."""
    idx = pd.date_range(pd.Timestamp(start, tz="UTC") - pd.Timedelta(hours=48), periods=48 + 48, freq="h")
    c = np.r_[np.full(47, 100.0), 100.5, closes, np.full(48 - len(closes), closes[-1])].astype(float)
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c, "volume": 1.0}, index=idx)


def run(closes, exits):
    c = cfg({"long_entry": FIRE}, direction="long_only", exits=exits, start="2023-01-02", end="2023-01-03", fee=0)
    return run_backtest(c, path(closes)).trades


def test_target_shrinks_with_time_and_fills_at_the_open():
    # entry 100.5 at 00:00. Price sits at +4% from hour 0: below the 6% target until the target becomes 3% at hour 4
    t = run([104.52] * 20, {"take_profit_steps": [[0, 0.06], [4, 0.03]]})
    assert t.exit_reason[0] == "take profit" and t.exit_time[0] == pd.Timestamp("2023-01-02 04:00", tz="UTC")
    assert t.exit_price[0] == pytest.approx(104.52)         # already beyond 3%: fills at the open, not at 103.515


def test_first_target_is_hit_exactly():
    t = run([103.0, 108.0] + [108.0] * 10, {"take_profit_steps": [[0, 0.06], [4, 0.03]]})
    assert t.exit_price[0] == pytest.approx(100.5 * 1.06) and t.exit_time[0] == pd.Timestamp("2023-01-02 01:00", tz="UTC")


def test_max_hold_exits_at_the_open():
    t = run(list(np.linspace(100.6, 103, 20)), {"max_hold_hours": 5})
    assert len(t) == 1 and t.exit_reason[0] == "time exit"
    assert t.exit_time[0] == pd.Timestamp("2023-01-02 05:00", tz="UTC")


@pytest.mark.parametrize("steps", [[[1, 0.1]], [[0, 0.1], [0, 0.05]], [[0, 1.5]], []])
def test_bad_steps_are_rejected(steps):
    with pytest.raises(ValueError):
        cfg({"long_entry": "true"}, direction="long_only", exits={"take_profit_steps": steps})


def test_unset_new_fields_keep_old_hashes():
    from test_engine import STRATEGIES
    from backtest import load_config
    assert load_config(STRATEGIES / "ema_10_20_trend120.toml").config_hash() == "23396affa36e35d7"


def test_new_functions_by_hand():
    idx = pd.date_range("2023-01-01", periods=5, freq="h", tz="UTC")
    b = pd.DataFrame({"open": [10, 11, 12, 11, 13], "high": [12, 13, 14, 12, 15], "low": [9, 10, 11, 8, 12],
                      "close": [11, 12, 11, 12, 14], "volume": 1}, index=idx, dtype=float)
    # true range: 3 (no prior close), 3, 3, 4, 3
    assert list(parse_rule("true_range() >= 4").evaluate(b)) == [False, False, False, True, False]
    assert list(parse_rule("larger(open, close) > 11.5").evaluate(b)) == [False, True, True, True, True]
    assert list(parse_rule("smaller(open, close) < 11").evaluate(b)) == [True, False, False, False, False]
    assert list(parse_rule("close <= quantile(close, 3, 0.5)").evaluate(b)) == [False, False, True, True, False]


@pytest.mark.parametrize("rule", ["quantile(close, 10, 2) > 1", "quantile(close, 10, 1.5) > 1", "true_range(5) > 1"])
def test_bad_new_calls(rule):
    with pytest.raises(ValueError):
        parse_rule(rule)

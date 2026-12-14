"""C3 tests: metrics on hand-made numbers, regime breakdown timing, bootstrap, report and figure."""
import json

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from backtest import BacktestConfig
from backtest.engine import run_backtest
from backtest.metrics import (compute_metrics, daily_returns, drawdown_spells, regime_breakdown,
                              return_metrics, sharpe_diff_ci, trade_metrics)
from backtest.report import plot_equity, to_report
from test_engine import make_hourly


def hourly_equity(daily_closes, start="2023-01-01"):
    """Hourly equity whose last value each day is the given daily close."""
    idx = pd.date_range(start, periods=24 * len(daily_closes), freq="h", tz="UTC")
    return pd.Series(np.repeat(daily_closes, 24), index=idx, dtype=float)


def test_return_metrics_hand_check():
    eq = hourly_equity([1.10, 0.99, 1.21, 1.21])
    r = daily_returns(eq)
    assert np.allclose(r, [0.10, -0.10, 1.21 / 0.99 - 1, 0.0])
    m = return_metrics(eq)
    assert m["total_return"] == pytest.approx(0.21)
    assert m["max_drawdown"] == pytest.approx(0.99 / 1.10 - 1)
    assert m["max_drawdown_days"] == 1
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(365))
    assert m["cagr"] == pytest.approx(1.21 ** (365 / 4) - 1)


def test_drawdown_spells_include_ongoing_spell():
    eq = hourly_equity([1.0, 1.2, 1.1, 1.0, 1.3, 1.25, 1.2])
    assert list(drawdown_spells(eq)) == [2, 2]          # Jan 3-4 (recovered Jan 5), Jan 6-7 (still under)


def test_trade_metrics_hand_check():
    t = pd.DataFrame({"return": [0.10, -0.05, 0.02, -0.01], "side": ["long", "short", "long", "long"],
                      "entry_time": pd.to_datetime(["2023-01-01 00:00"] * 4, utc=True),
                      "exit_time": pd.to_datetime(["2023-01-01 10:00", "2023-01-01 20:00",
                                                   "2023-01-02 00:00", "2023-01-01 02:00"], utc=True)})
    m = trade_metrics(t)
    assert m["win_rate"] == 0.5 and m["profit_factor"] == pytest.approx(0.12 / 0.06)
    assert m["expectancy"] == pytest.approx(0.015) and m["avg_holding_hours"] == pytest.approx(14.0)
    assert (m["long_trades"], m["short_trades"]) == (3, 1)


@pytest.fixture(scope="module")
def bnh_result():
    cfg = BacktestConfig.model_validate({
        "meta": {"name": "bnh"}, "market": {"direction": "long_only"}, "rules": {"long_entry": "true"},
        "backtest": {"start": "2023-01-02", "end": "2023-06-30"}})
    return run_backtest(cfg, make_hourly())


def test_compute_metrics_buy_and_hold(bnh_result):
    m = compute_metrics(bnh_result)
    assert m["gross_total_return"] == pytest.approx(m["benchmark_total_return"], rel=1e-9)
    assert m["exposure"] == 1.0 and m["trades"] == 1
    assert m["fees_paid"] == pytest.approx(2 * 0.0006, rel=0.2)   # exit fee scales with the exit notional


def test_regime_breakdown_uses_previous_days_call(bnh_result):
    days = pd.date_range("2022-12-31", "2023-06-30", freq="D", tz="UTC")
    calls = pd.Series(0, index=days)
    calls.loc["2023-03-01"] = 2                          # governs 2023-03-02 only
    b = regime_breakdown(bnh_result, calls)
    r = daily_returns(bnh_result.hourly["equity"])
    assert b.loc["turbulent", "days"] == 1
    assert b.loc["turbulent", "ann_return"] == pytest.approx(r.loc["2023-03-02"] * 365)


def test_sharpe_diff_bootstrap_is_deterministic_and_sane():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2023-01-01", periods=500, freq="D", tz="UTC")
    a = pd.Series(rng.normal(0.002, 0.02, 500), index=idx)
    same = sharpe_diff_ci(a, a)
    assert same["diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    b = pd.Series(rng.normal(0.0, 0.02, 500), index=idx)
    assert sharpe_diff_ci(a, b) == sharpe_diff_ci(a, b)          # fixed seed -> identical
    res = sharpe_diff_ci(a, b)
    assert res["ci_low"] < res["diff"] < res["ci_high"]


def test_report_is_json_and_figure_renders(bnh_result, tmp_path):
    rep = to_report(bnh_result)
    json.dumps(rep)                                       # must not raise
    assert rep["config_hash"] == bnh_result.config_hash and len(rep["equity_curve"]["date"]) <= 401
    fig = plot_equity({"Buy & hold (strategy)": bnh_result}, "test", tmp_path / "eq.png")
    assert (tmp_path / "eq.png").stat().st_size > 10_000
    matplotlib.pyplot.close(fig)

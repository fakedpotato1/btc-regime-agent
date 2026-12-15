"""C7 tests: the regime analysis the agent reads."""
import json

import pytest

from backtest.analysis import MIN_REGIME_TRADES, full_report
from backtest.engine import run_backtest
from backtest.metrics import compute_metrics
from test_engine import cfg, make_forecasts, make_hourly

RULES = {"long_entry": "ema(close, 10) > ema(close, 30)", "short_entry": "ema(close, 10) < ema(close, 30)"}


@pytest.fixture(scope="module")
def data():
    return make_hourly(), make_forecasts()


@pytest.fixture(scope="module")
def report(data):
    return full_report(cfg(RULES, end="2023-12-31"), *data)


def test_report_is_json_and_complete(report):
    json.dumps(report, allow_nan=False)
    a = report["regime_analysis"]
    assert a["available"] and len(a["sizing_comparison"]) == 15 and a["caveats"]


def test_days_and_trades_are_split_without_loss(report):
    for rows in report["regime_analysis"]["by_predicted_regime"].values():
        assert sum(r["days"] for r in rows.values()) == 364          # Jan 2 to Dec 31
        assert sum(r["trades_entered"] for r in rows.values()) == report["metrics"]["trades"]


def test_sizing_rows_match_direct_runs(report, data):
    s = report["regime_analysis"]["sizing_comparison"]
    direct = {}
    for rule in ("none", "A"):
        c = cfg(RULES, end="2023-12-31", sizing={"rule": rule, "model": "har"})
        direct[rule] = compute_metrics(run_backtest(c, *data))
    assert s["none"]["sharpe"] == pytest.approx(direct["none"]["sharpe"])
    assert s["har_A"]["sharpe"] == pytest.approx(direct["A"]["sharpe"])
    assert s["har_A"]["helped"] == (direct["A"]["sharpe"] > direct["none"]["sharpe"]
                                    and direct["A"]["max_drawdown"] > direct["none"]["max_drawdown"])


def test_few_trades_are_flagged(data):
    r = full_report(cfg({"long_entry": "true"}, direction="long_only", end="2023-12-31"), *data)
    assert r["metrics"]["trades"] < MIN_REGIME_TRADES
    assert len(r["regime_analysis"]["warnings"]) == 6          # 2 models x 3 regimes


def test_analysis_uses_only_the_forecast_window(data):
    r = full_report(cfg(RULES, start="2022-09-01", end="2023-12-31"), *data)
    assert r["regime_analysis"]["window"]["start"] == "2023-01-02"
    early = full_report(cfg(RULES, start="2022-09-01", end="2023-01-31"), *data)
    assert not early["regime_analysis"]["available"] and "overlap" in early["regime_analysis"]["reason"]

"""What the app tells a user about a strategy: the backtest, its split by PREDICTED regime, and
whether regime sizing would have helped. Every number comes from the engine; the LLM only explains it.
"""
import numpy as np
import pandas as pd

from .config import FORECAST_END, FORECAST_START, BacktestConfig
from .data import load_forecasts, load_hourly
from .engine import run_backtest
from .metrics import REGIME_NAMES, compute_metrics, regime_breakdown
from .report import _clean, to_report
from .sizing import hysteresis_calls

SIZING_RULES = "ABCDEFG"
MIN_WINDOW_DAYS, MIN_REGIME_DAYS, MIN_REGIME_TRADES = 90, 60, 10
COMPARE = ["total_return", "sharpe", "max_drawdown", "calmar", "avg_abs_position", "fees_paid"]
CAVEATS = [
    "The HAR forecast hasn't been shown to beat the simple baseline (next week = this week).",
    "In this project's main test (2025-26), regime sizing didn't help a simple EMA 20/50 strategy.",
    "The forecast is about how much BTC moves, not which way.",
    "Many sizing rules are compared, so the best one may look good by luck. Past results don't predict future ones.",
    "Fees are included; funding costs and slippage are not.",
    "Regime days here use a smoothed call (turbulent above 60% until it drops below 40%), so they can differ from the "
    "live forecast's call.",
]


def _variant(cfg, start, end, rule="none", model="har"):
    raw = cfg.model_dump()
    raw["sizing"] = {"rule": rule, "model": model}
    raw["backtest"].update(start=start, end=end)
    return BacktestConfig.model_validate(raw)


def _records(table: pd.DataFrame) -> dict:
    return {name: {k: _clean(v) for k, v in row.items()} for name, row in table.to_dict("index").items()}


def _by_regime(plain, fc, model):
    calls = hysteresis_calls(fc[[f"{model}_p_{c}" for c in REGIME_NAMES.values()]])
    table = regime_breakdown(plain, calls)
    # trades are counted under the call that governed their entry day
    governing = calls.copy()
    governing.index = governing.index + pd.Timedelta(days=1)
    governing = governing.reindex(pd.date_range(governing.index.min(), governing.index.max(), freq="D")).ffill(limit=7)
    entry_days = pd.DatetimeIndex(pd.to_datetime(plain.trades["entry_time"], utc=True)).floor("D")
    entry_calls = governing.reindex(entry_days).to_numpy()
    returns = plain.trades["return"].to_numpy(dtype=float)
    for k, name in REGIME_NAMES.items():
        mine = returns[entry_calls == k]
        table.loc[name, "trades_entered"] = len(mine)
        table.loc[name, "avg_trade_return"] = mine.mean() if len(mine) else np.nan
    out = _records(table)
    for row in out.values():
        row["days"], row["trades_entered"] = int(row["days"]), int(row["trades_entered"])
    return out


def regime_analysis(cfg, hourly=None, forecasts=None) -> dict:
    """Unsized strategy by predicted regime, plus every sizing rule, on the days that have
    out-of-sample forecasts. Returns {"available": False, "reason": ...} if there are too few."""
    start, end = max(cfg.backtest.start, FORECAST_START), min(cfg.backtest.end, FORECAST_END)
    if (end - start).days + 1 < MIN_WINDOW_DAYS:
        return {"available": False, "reason": f"fewer than {MIN_WINDOW_DAYS} days overlap the out-of-sample "
                                              f"forecasts ({FORECAST_START} to {FORECAST_END})"}
    hourly = load_hourly() if hourly is None else hourly
    fc = load_forecasts() if forecasts is None else forecasts
    run = lambda rule, model: run_backtest(_variant(cfg, start, end, rule, model), hourly, fc)

    plain = run("none", "har")
    base = compute_metrics(plain)
    by_regime = {m: _by_regime(plain, fc, m) for m in ("har", "persistence")}
    sizing = {"none": {k: _clean(base[k]) for k in COMPARE}}
    for model in ("har", "persistence"):
        for rule in SIZING_RULES:
            m = compute_metrics(run(rule, model))
            sizing[f"{model}_{rule}"] = {**{k: _clean(m[k]) for k in COMPARE},
                                         "helped": bool(m["sharpe"] > base["sharpe"]
                                                        and m["max_drawdown"] > base["max_drawdown"])}
    warnings = []
    for model, rows in by_regime.items():
        for name, row in rows.items():
            if row["days"] < MIN_REGIME_DAYS or row["trades_entered"] < MIN_REGIME_TRADES:
                source = "HAR" if model == "har" else "baseline"
                warnings.append(f"Too few {name} days under the {source} forecast to judge "
                                f"({row['days']} days, {row['trades_entered']} trades).")
    return {"available": True, "window": {"start": str(start), "end": str(end)},
            "by_predicted_regime": by_regime, "sizing_comparison": sizing,
            "warnings": warnings, "caveats": CAVEATS}


def full_report(cfg, hourly=None, forecasts=None) -> dict:
    """The JSON-ready report the agent reads: the run as configured + the regime analysis."""
    hourly = load_hourly() if hourly is None else hourly
    report = to_report(run_backtest(cfg, hourly, forecasts))
    report["regime_analysis"] = regime_analysis(cfg, hourly, forecasts)
    return report

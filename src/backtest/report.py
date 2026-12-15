"""Reporting: equity-curve figure and a JSON-ready report (saved to MongoDB in phase 5)."""
import math

import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd

from .metrics import compute_metrics

# Fixed categorical order (never cycled); buy & hold is always neutral grey.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#008a17"]
BENCHMARK_COLOR = "#666666"
DRAWDOWN_RED = "#dc3c3d"


def plot_equity(results: dict, title: str, path=None, log: bool = True):
    """Equity curves (net) for one or more runs plus buy & hold, with a drawdown panel below."""
    if len(results) > len(SERIES_COLORS):
        raise ValueError(f"at most {len(SERIES_COLORS)} runs per chart; split into several charts")
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True,
                                      gridspec_kw={"height_ratios": [2.3, 1], "hspace": 0.08})
    first = next(iter(results.values()))
    series = {name: (r.hourly["equity"], SERIES_COLORS[i], 2.0) for i, (name, r) in enumerate(results.items())}
    series["Buy & hold"] = (first.hourly["benchmark"], BENCHMARK_COLOR, 1.6)
    single = len(results) == 1
    ends = []
    for name, (eq, color, lw) in series.items():
        daily = eq.resample("1D").last().dropna()
        top.plot(daily.index, daily, color=color, lw=lw, label=name)
        ends.append((daily.iloc[-1], f"{name}  {daily.iloc[-1] - 1:+.0%}", daily.index[-1]))
        dd = daily / daily.cummax() - 1
        if name == "Buy & hold":                       # benchmark: a plain grey line for reference
            bottom.plot(dd.index, dd, color=BENCHMARK_COLOR, lw=1.1, label=f"{name} drawdown")
        elif single:                                   # one strategy: red line with a light red fill
            bottom.fill_between(dd.index, dd, 0, color=DRAWDOWN_RED, alpha=0.18, lw=0)
            bottom.plot(dd.index, dd, color=DRAWDOWN_RED, lw=1.3, label=f"{name} drawdown")
        else:                                          # several: lines in their own colours, no fills
            bottom.plot(dd.index, dd, color=color, lw=1.2)
    if log:
        top.set_yscale("log")
        lo, hi = top.get_ylim()
        ticks = [t for t in (0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 10, 15, 20) if lo <= t <= hi]
        top.yaxis.set_major_locator(mt.FixedLocator(ticks))
        top.yaxis.set_minor_locator(mt.NullLocator())
    top.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:g}×"))
    _end_labels(top, ends, log)
    top.axhline(1, color="#999999", lw=0.8, ls=":")
    top.set_ylabel("Growth of 1" + (" (log scale)" if log else ""))
    bottom.set_ylabel("Drawdown")
    bottom.yaxis.set_major_formatter(mt.PercentFormatter(1.0, decimals=0))
    for ax in (top, bottom):
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    rows = math.ceil(len(series) / 3)                  # legend sits above the plot, never over a line
    top.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, borderaxespad=0.2)
    if single:
        bottom.legend(loc="lower left", frameon=False, fontsize=8.5)
    top.set_title(title, loc="left", fontsize=11, color="#191919", pad=10 + 17 * rows)
    fig.subplots_adjust(right=0.84)
    if path:
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def _end_labels(ax, ends, log, min_gap=0.05):
    """Direct labels just right of the plot, at each line's end value, nudged apart so they never overlap."""
    lo, hi = ax.get_ylim()
    if log:
        to_u = lambda v: (np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo))
    else:
        to_u = lambda v: (v - lo) / (hi - lo)
    items = sorted(ends, key=lambda e: e[0])
    pos = [to_u(e[0]) for e in items]
    for k in range(1, len(pos)):                      # push labels up until they are min_gap apart
        pos[k] = max(pos[k], pos[k - 1] + min_gap)
    overflow = max(0.0, pos[-1] - 0.98) if pos else 0.0
    for (_, text, _), u in zip(items, pos):
        ax.text(1.01, u - overflow, text, transform=ax.transAxes, va="center", fontsize=9, color="#191919")


def _clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if (math.isnan(v) or math.isinf(v)) else float(v)
    return v


def to_report(result, max_points: int = 400) -> dict:
    """JSON-ready dict: config + hash + metrics + trades + a thinned daily equity curve."""
    m = result.metrics or compute_metrics(result)
    daily = result.hourly[["equity", "benchmark"]].resample("1D").last().dropna()
    step = max(1, math.ceil(len(daily) / max_points))
    curve = daily.iloc[::step]
    if curve.index[-1] != daily.index[-1]:
        curve = pd.concat([curve, daily.iloc[[-1]]])
    trades = result.trades.copy()
    for col in ("entry_time", "exit_time"):
        trades[col] = pd.to_datetime(trades[col]).dt.strftime("%Y-%m-%d %H:%M")
    return {
        "config": result.config.model_dump(mode="json"),
        "config_hash": result.config_hash,
        "metrics": {k: _clean(v) for k, v in m.items()},
        "trades": [{k: _clean(v) for k, v in row.items()} for row in trades.to_dict("records")],
        "equity_curve": {"date": [d.strftime("%Y-%m-%d") for d in curve.index],
                         "equity": [float(x) for x in curve["equity"]],
                         "benchmark": [float(x) for x in curve["benchmark"]]},
    }

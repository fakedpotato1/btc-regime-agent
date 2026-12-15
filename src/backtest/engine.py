"""The backtest engine: config -> hourly positions -> net and gross equity, trades.

Mechanics (plan section 7):
  * Rules are evaluated at the close of each strategy bar (1h, 4h or 1d) and act from the
    open of the next hourly bar.
  * Futures accounting: at each trade the engine buys or sells UNITS so that exposure =
    direction (-1, 0, +1) x regime multiplier x equity; units are then held (no hidden
    rebalancing) and P&L = units x price change. The multiplier is decided at the previous
    day's close; a changed multiplier resizes the units at 00:00 UTC.
  * Fee = fee rate x traded notional, on every entry, exit, flip and resize.
  * Take profit / stop loss are checked on every hourly bar against the entry price and filled
    exactly at that price (or at the open if the hour gaps through the stop). If both are hit
    in the same hour, the stop loss is assumed first.
  * After any exit (rule, TP or SL), that side re-arms only once its entry rule has been false
    at a bar close, so a still-true condition cannot re-enter instantly.
  * take_profit_steps: the target in force depends on the hours held; if the hour opens already
    beyond a newly lowered target, it fills at that open. max_hold_hours exits at the open of the
    first hour by which the position has been held that long.
  * A position still open at the end is closed at the last close, with its fee.
Nothing after `backtest.end` is loaded, so the run cannot use future data.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .data import PANDAS_FREQ, load_forecasts, load_hourly, resample
from .rules import parse_rule
from .sizing import daily_multiplier, hourly_multiplier


@dataclass
class BacktestResult:
    config: BacktestConfig
    config_hash: str
    hourly: pd.DataFrame          # equity, gross_equity, position (exposure), direction, multiplier, fee_paid, benchmark
    trades: pd.DataFrame          # one row per trade
    metrics: dict = field(default_factory=dict)   # filled in by metrics.py (C3)


def _signals(cfg: BacktestConfig, hourly: pd.DataFrame):
    """Rule values at each strategy-bar close, placed on that bar's last hourly row."""
    bars = resample(hourly, cfg.market.timeframe)
    allow_long = cfg.market.direction != "short_only"
    allow_short = cfg.market.direction != "long_only"
    out = {}
    for name, allowed in [("long_entry", allow_long), ("long_exit", allow_long),
                          ("short_entry", allow_short), ("short_exit", allow_short)]:
        text = getattr(cfg.rules, name)
        vals = parse_rule(text).evaluate(bars) if (text and allowed) else pd.Series(False, index=bars.index)
        out[name] = vals
    sig = pd.DataFrame(out)
    # the bar closes at its last available hourly row
    group = hourly.index if cfg.market.timeframe == "1h" else hourly.index.floor(PANDAS_FREQ[cfg.market.timeframe])
    last_hour = pd.Series(hourly.index, index=hourly.index).groupby(group).max()
    sig = sig.loc[sig.index.intersection(last_hour.index)]
    sig.index = pd.DatetimeIndex(last_hour.loc[sig.index].tolist())
    is_close = hourly.index.isin(sig.index)
    sig = sig.reindex(hourly.index, fill_value=False)
    return {k: sig[k].to_numpy(dtype=bool) for k in sig.columns}, is_close


def run_backtest(cfg: BacktestConfig, hourly: pd.DataFrame | None = None,
                 forecasts: pd.DataFrame | None = None) -> BacktestResult:
    bt = cfg.backtest
    start = pd.Timestamp(bt.start, tz="UTC")
    end = pd.Timestamp(bt.end, tz="UTC") + pd.Timedelta(hours=23)
    h = (load_hourly() if hourly is None else hourly).loc[:end]          # nothing after the end exists
    sig, is_close = _signals(cfg, h)

    first = int(np.searchsorted(h.index, start))
    hours = h.index[first:]
    if len(hours) == 0:
        raise ValueError("no data inside the backtest window")
    if cfg.sizing.rule == "none":
        mult = np.ones(len(hours))
    else:
        fc = load_forecasts() if forecasts is None else forecasts
        mult = hourly_multiplier(daily_multiplier(cfg.sizing.rule, cfg.sizing.model, fc), hours)

    o, hi, lo, c = (h[k].to_numpy() for k in ["open", "high", "low", "close"])
    fee, tp, sl = bt.fee, cfg.exits.take_profit, cfg.exits.stop_loss
    steps, max_hold = cfg.exits.take_profit_steps, cfg.exits.max_hold_hours
    n = len(hours)
    rec = {k: np.empty(n) for k in ["equity", "gross_equity", "position", "direction", "fee_paid"]}
    trades = []

    eq = gross = 1.0
    q = qg = 0.0                     # units held (net and gross books); target = intended exposure
    target, direction, fees = 0.0, 0, 0.0
    entry_px, entry_time, entry_eq = np.nan, None, None
    pending, pending_why = None, None
    armed = {1: True, -1: True}

    def decide(i):
        """State machine at a strategy-bar close: returns (new direction or None, reason)."""
        le, lx, se, sx = sig["long_entry"][i], sig["long_exit"][i], sig["short_entry"][i], sig["short_exit"][i]
        if not le:
            armed[1] = True
        if not se:
            armed[-1] = True
        go_long, go_short = le and armed[1], se and armed[-1]
        if direction == 0:
            if go_long and not go_short:
                return 1, "entry"
            if go_short and not go_long:
                return -1, "entry"
        elif direction == 1:
            if go_short:
                return -1, "flip"
            if lx:
                return 0, "exit rule"
        elif direction == -1:
            if go_long:
                return 1, "flip"
            if sx:
                return 0, "exit rule"
        return None, None

    def pay(notional):
        """Charge the fee on a traded notional; fee_paid accumulates it as a fraction of equity."""
        nonlocal eq, fees
        cost = fee * notional
        fees += cost / eq
        eq -= cost

    def close_trade(t, px, why):
        trades.append({"entry_time": entry_time, "exit_time": t, "side": "long" if direction == 1 else "short",
                       "entry_price": entry_px, "exit_price": px, "return": eq / entry_eq - 1, "exit_reason": why})

    if first > 0 and is_close[first - 1]:                      # bar that closes exactly at the start
        pending, pending_why = decide(first - 1)

    for j in range(n):
        i = first + j
        ref = c[i - 1] if i > 0 else o[i]
        held = (hours[j] - entry_time).total_seconds() / 3600 if direction != 0 else 0.0
        if max_hold and direction != 0 and pending is None and held >= max_hold:
            pending, pending_why = 0, "time exit"
        new_dir = direction if pending is None else pending
        new_target = new_dir * mult[j]
        # 1) carry the held units from the previous close to this open
        eq += q * (o[i] - ref)
        gross += qg * (o[i] - ref)
        # 2) trade at the open: direction change and/or regime resize
        if new_dir != direction:
            if direction != 0:
                pay(abs(q) * o[i])
                close_trade(hours[j], o[i], pending_why)
                if pending_why in ("exit rule", "time exit"):
                    armed[direction] = False
                q = qg = 0.0
            if new_dir != 0:
                entry_px, entry_time, entry_eq = o[i], hours[j], eq
                q, qg = new_target * eq / o[i], new_target * gross / o[i]
                pay(abs(q) * o[i])
        elif new_dir != 0 and new_target != target:            # regime resize, same direction
            q_new = new_target * eq / o[i]
            pay(abs(q_new - q) * o[i])
            q, qg = q_new, new_target * gross / o[i]
        target, direction, pending, ref = new_target, new_dir, None, o[i]
        # 3) intrahour take profit / stop loss, else mark to the close
        exited = False
        if steps and direction != 0:
            held = (hours[j] - entry_time).total_seconds() / 3600
            tp = [f for start_h, f in steps if held >= start_h][-1]
        if direction != 0 and (tp or sl):
            sl_px = entry_px * (1 - direction * sl) if sl else None
            tp_px = entry_px * (1 + direction * tp) if tp else None
            hit_sl = bool(sl) and (lo[i] <= sl_px if direction == 1 else hi[i] >= sl_px)
            hit_tp = bool(tp) and (hi[i] >= tp_px if direction == 1 else lo[i] <= tp_px)
            if hit_sl or hit_tp:
                if hit_sl:   # stop first; a gap through the stop fills at the open
                    px = min(sl_px, o[i]) if direction == 1 else max(sl_px, o[i])
                else:
                    px = tp_px
                    if steps:                                  # the target just stepped below the market
                        px = max(tp_px, o[i]) if direction == 1 else min(tp_px, o[i])
                eq += q * (px - ref); gross += qg * (px - ref)
                pay(abs(q) * px)
                close_trade(hours[j], px, "stop loss" if hit_sl else "take profit")
                armed[direction] = False
                q = qg = target = 0.0
                direction, exited = 0, True
        if not exited:
            eq += q * (c[i] - ref)
            gross += qg * (c[i] - ref)
        # 4) strategy-bar close: decide what happens at the next open
        if is_close[i]:
            pending, pending_why = decide(i)
        for k, v in [("equity", eq), ("gross_equity", gross), ("position", q * c[i] / eq if q else 0.0),
                     ("direction", direction), ("fee_paid", fees)]:
            rec[k][j] = v

    if direction != 0:                                         # close what is still open at the end
        pay(abs(q) * c[first + n - 1])
        close_trade(hours[-1], c[first + n - 1], "end of test")
        rec["equity"][-1], rec["fee_paid"][-1] = eq, fees

    out = pd.DataFrame(rec, index=hours)
    out["multiplier"] = mult
    out["benchmark"] = h["close"].iloc[first:].to_numpy() / o[first]   # buy & hold, no fees
    tr = pd.DataFrame(trades, columns=["entry_time", "exit_time", "side", "entry_price",
                                       "exit_price", "return", "exit_reason"])
    return BacktestResult(config=cfg, config_hash=cfg.config_hash(), hourly=out, trades=tr)

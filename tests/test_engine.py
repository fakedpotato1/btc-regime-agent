"""C2 tests: engine timing, fees, exits, sizing and look-ahead, on synthetic hourly data."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest import BacktestConfig, load_config
from backtest.engine import run_backtest
from backtest.sizing import daily_multiplier, hourly_multiplier

STRATEGIES = Path(__file__).resolve().parents[1] / "strategies"
FEE = 0.0006


def make_hourly(start="2022-06-01", end="2024-12-31 23:00", seed=1):
    idx = pd.date_range(start, end, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    close = 20000 * np.exp(np.cumsum(rng.normal(0, 0.006, len(idx))))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 0.003, len(idx)))
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * (1 + spread),
                         "low": np.minimum(open_, close) * (1 - spread), "close": close,
                         "volume": 1.0}, index=idx)


def make_forecasts(start="2022-12-01", end="2024-12-31", seed=2):
    idx = pd.date_range(start, end, freq="D", tz="UTC")
    rng = np.random.default_rng(seed)
    fc = pd.DataFrame(index=idx)
    for m in ["har", "persistence"]:
        p = rng.dirichlet([1, 1, 1], len(idx))
        fc[f"{m}_p_calm"], fc[f"{m}_p_normal"], fc[f"{m}_p_turbulent"] = p.T
        fc[f"{m}_vol"] = rng.uniform(0.3, 1.0, len(idx))
    fc["y"] = rng.integers(0, 3, len(idx))
    fc.attrs["vol_target"] = 0.5
    return fc


def cfg(rules, timeframe="1h", direction="long_short", exits=None, sizing=None,
        start="2023-01-02", end="2023-03-31", fee=FEE):
    return BacktestConfig.model_validate({
        "meta": {"name": "t"}, "market": {"timeframe": timeframe, "direction": direction},
        "rules": rules, "exits": exits or {}, "sizing": sizing or {"rule": "none"},
        "backtest": {"start": start, "end": end, "fee": fee}})


@pytest.fixture(scope="module")
def hourly():
    return make_hourly()


def test_buy_and_hold_futures_accounting(hourly):
    r = run_backtest(cfg({"long_entry": "true"}, direction="long_only"), hourly)
    h = hourly.loc["2023-01-02":"2023-03-31 23:00"]
    # signal at the 2023-01-01 23:00 close -> buy 1/open units at the 2023-01-02 00:00 open (fee f),
    # hold them, sell at the last close (fee f x exit notional): equity = (1 + R)(1 - f) - f
    growth = h.close.iloc[-1] / h.open.iloc[0]
    want = growth * (1 - FEE) - FEE
    assert r.hourly.equity.iloc[-1] == pytest.approx(want, rel=1e-12)
    assert r.hourly.gross_equity.iloc[-1] == pytest.approx(h.close.iloc[-1] / h.open.iloc[0], rel=1e-12)
    assert len(r.trades) == 1 and r.trades.exit_reason.iloc[0] == "end of test"


def test_daily_signal_acts_from_next_day_open(hourly):
    h = hourly.copy()
    # force a known daily signal: close on 2023-01-05 above a huge threshold only that day
    rule = {"long_entry": "close > 1e9", "long_exit": "false"}
    h.loc["2023-01-05 23:00", ["close", "high"]] = 2e9
    r = run_backtest(cfg(rule, timeframe="1d", direction="long_only"), h)
    entered = r.hourly.index[r.hourly.direction != 0][0]
    assert entered == pd.Timestamp("2023-01-06 00:00", tz="UTC")


def test_flip_pays_fee_twice(hourly):
    flat = cfg({"long_entry": "true"}, direction="long_only", fee=0.0)
    both = cfg({"long_entry": "close > prev(close, 1)", "short_entry": "close < prev(close, 1)"})
    r = run_backtest(both, hourly)
    # every trade pays one entry fee and one exit fee, each about f x equity (exposure ~ 1)
    assert r.hourly.fee_paid.iloc[-1] == pytest.approx(FEE * 2 * len(r.trades), rel=0.01)
    assert (r.trades.exit_reason == "flip").any()
    assert run_backtest(flat, hourly).hourly.fee_paid.iloc[-1] == 0


def _spike(hourly, when, high=None, low=None):
    h = hourly.copy()
    if high is not None:
        h.loc[when, "high"] = high
    if low is not None:
        h.loc[when, "low"] = low
    return h


def test_take_profit_fills_exactly_and_blocks_reentry(hourly):
    c = cfg({"long_entry": "true"}, direction="long_only", exits={"take_profit": 0.05})
    entry = hourly.loc["2023-01-02 00:00", "open"]
    h = _spike(hourly, "2023-01-03 10:00", high=entry * 1.2)
    r = run_backtest(c, h)
    first = r.trades.iloc[0]
    assert first.exit_reason == "take profit" and first.exit_price == pytest.approx(entry * 1.05)
    assert len(r.trades) == 1          # 'true' never turns false, so it never re-arms


def test_same_hour_tp_and_sl_assumes_stop_first(hourly):
    c = cfg({"long_entry": "true"}, direction="long_only", exits={"take_profit": 0.05, "stop_loss": 0.05})
    entry = hourly.loc["2023-01-02 00:00", "open"]
    h = _spike(hourly, "2023-01-03 10:00", high=entry * 1.2, low=entry * 0.8)
    t = run_backtest(c, h).trades.iloc[0]
    assert t.exit_reason == "stop loss" and t.exit_price == pytest.approx(min(entry * 0.95, h.loc["2023-01-03 10:00", "open"]))


def test_short_stop_loss_is_above_entry(hourly):
    c = cfg({"short_entry": "true"}, direction="short_only", exits={"stop_loss": 0.04})
    entry = hourly.loc["2023-01-02 00:00", "open"]
    h = _spike(hourly, "2023-01-04 05:00", high=entry * 1.5)
    t = run_backtest(c, h).trades.iloc[0]
    assert t.side == "short" and t.exit_reason == "stop loss" and t.exit_price >= entry * 1.04 - 1e-9


def test_regime_multiplier_uses_previous_days_forecast(hourly):
    fc = make_forecasts()
    r = run_backtest(cfg({"long_entry": "true"}, direction="long_only", sizing={"rule": "B"}), hourly, fc)
    want = 1 - fc.loc["2023-01-09", "har_p_turbulent"]          # forecast made at the close of Jan 9
    day = r.hourly.loc["2023-01-10 00:00":"2023-01-10 23:00"]
    assert np.allclose(day["multiplier"], want)
    # units are set at the 00:00 open to `want` x equity, so exposure at the 00:00 open is exactly `want`
    first = day.iloc[0]
    o = make_hourly().loc["2023-01-10 00:00", ["open", "close"]]
    units = first["position"] * first["equity"] / o["close"]
    eq_at_open = first["equity"] - units * (o["close"] - o["open"])
    assert units * o["open"] / eq_at_open == pytest.approx(want, rel=1e-3)


def test_sizing_rules_stay_in_bounds():
    fc = make_forecasts()
    for rule in "ABCDEFG":
        for model in ["har", "persistence"]:
            m = daily_multiplier(rule, model, fc)
            assert m.between(0, 1).all(), (rule, model)
    assert set(daily_multiplier("A", "oracle", fc).unique()) <= {0.5, 1.0}


def test_trend_friendly_rules_hand_check():
    # a surely-calm, a surely-normal and a surely-turbulent day, then a mixed one
    idx = pd.date_range("2023-01-01", periods=4, freq="D", tz="UTC")
    fc = pd.DataFrame([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0.3, 0.2]], index=idx,
                      columns=["har_p_calm", "har_p_normal", "har_p_turbulent"], dtype=float)
    assert np.allclose(daily_multiplier("E", "har", fc), [0.5, 1, 1, 0.5])
    assert np.allclose(daily_multiplier("F", "har", fc), [0, 1, 1, 0.5])
    assert np.allclose(daily_multiplier("G", "har", fc), [0.25, 0.5, 1, 0.475])


def test_missing_forecast_day_keeps_previous_sizing():
    fc = make_forecasts().drop(pd.Timestamp("2023-02-10", tz="UTC"))
    daily = daily_multiplier("B", "har", fc)
    hours = pd.date_range("2023-02-11", periods=24, freq="h", tz="UTC")
    assert np.allclose(hourly_multiplier(daily, hours), daily.loc["2023-02-09"])


@pytest.mark.parametrize("path", sorted(STRATEGIES.glob("*.toml")), ids=lambda p: p.stem)
def test_no_lookahead_for_every_shipped_strategy(path, hourly):
    c = load_config(path)
    fc = make_forecasts()
    base = run_backtest(c, hourly, fc).hourly
    cut = pd.Timestamp("2023-09-01", tz="UTC")
    shocked = hourly.copy()
    shocked.loc[cut:, ["open", "high", "low", "close"]] *= 1.3          # rewrite the future
    after = run_backtest(c, shocked, fc).hourly
    before = base.index < cut
    pd.testing.assert_frame_equal(after.loc[before, ["position", "direction"]],
                                  base.loc[before, ["position", "direction"]])
    assert np.allclose(after.loc[before, "equity"], base.loc[before, "equity"])

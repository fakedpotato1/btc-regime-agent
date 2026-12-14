"""C4 - the phase 3 gate (plan section 7).

1. A hand-calculated 10-bar example matches the engine exactly, including one TP and one SL exit.
2. No look-ahead on REAL data for every ready-made strategy (synthetic version: test_engine.py).
3. Plain EMA 20/50 reconciles with the independent `backtesting.py` library.
4. Forbidden expressions are rejected (test_rules_and_config.py, 15 cases).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtest import BacktestConfig, load_config
from backtest.data import load_hourly, resample
from backtest.engine import run_backtest
from backtest.metrics import compute_metrics

REPO = Path(__file__).resolve().parents[1]
HAS_DATA = (REPO / "data" / "raw" / "binance_btcusdt_1h.parquet").exists()
needs_data = pytest.mark.skipif(not HAS_DATA, reason="raw BTC data not available")


# ---------------------------------------------------------------- 1. hand calculation
def test_hand_calculated_ten_bars():
    """Long when close > 100; TP +5%, SL -3%; fee 0.1%.

    bar  time   open   high   low    close   what happens
     0   23:00   99    101    98     101     close > 100 -> buy at the next open
     1   00:00  100    102    99     102     ENTER long at 100 (TP 105, SL 97)
     2   01:00  102    106   101     104     high 106 >= 105 -> TAKE PROFIT at 105; rule still true -> not re-armed
     3   02:00  104    104    98      99     flat; close < 100 -> rule false -> re-armed
     4   03:00   99    102    98.5   101     close > 100 -> buy at the next open
     5   04:00  101    101.5  97.5    98     ENTER at 101 (SL 97.97); low 97.5 -> STOP LOSS at 97.97
     6   05:00   98    100    97      99     flat; rule false
     7   06:00   99    103    99     102     close > 100 -> buy at the next open
     8   07:00  102    104   101     103     ENTER at 102
     9   08:00  103    104   102     104     end of test: close at 104

    Futures accounting: each trade turns equity E into E x [(1 + R)(1 - f) - f], where R is the
    price return of the trade (entry fee f x E, exit fee f x E x (1 + R)), with f = 0.001.
    """
    f = 0.001
    bars = pd.DataFrame(
        [[99, 101, 98, 101], [100, 102, 99, 102], [102, 106, 101, 104], [104, 104, 98, 99],
         [99, 102, 98.5, 101], [101, 101.5, 97.5, 98], [98, 100, 97, 99], [99, 103, 99, 102],
         [102, 104, 101, 103], [103, 104, 102, 104]],
        columns=["open", "high", "low", "close"],
        index=pd.date_range("2023-01-01 23:00", periods=10, freq="h", tz="UTC"), dtype=float)
    bars["volume"] = 1.0
    cfg = BacktestConfig.model_validate({
        "meta": {"name": "hand"}, "market": {"timeframe": "1h", "direction": "long_only"},
        "rules": {"long_entry": "close > 100"}, "exits": {"take_profit": 0.05, "stop_loss": 0.03},
        "backtest": {"start": "2023-01-02", "end": "2023-01-03", "fee": f}})
    r = run_backtest(cfg, bars)

    t = r.trades
    assert list(t.exit_reason) == ["take profit", "stop loss", "end of test"]
    assert list(t.entry_price) == [100, 101, 102]
    assert np.allclose(t.exit_price, [105, 97.97, 104])
    growth = [1.05, 97.97 / 101, 104 / 102]
    per_trade = [g * (1 - f) - f for g in growth]
    assert np.allclose(t["return"], [x - 1 for x in per_trade])

    e = r.hourly.equity
    assert e.iloc[0] == pytest.approx(1 - f + 0.01 * (102 - 100))                # bar 1 close: 1/100 units
    assert e.iloc[1] == pytest.approx(per_trade[0])                              # after the TP
    assert e.iloc[3] == e.iloc[2] == e.iloc[1]                                   # flat bars 3-4
    assert e.iloc[-1] == pytest.approx(np.prod(per_trade), rel=1e-12)
    assert list(r.hourly.direction) == [1, 0, 0, 0, 0, 0, 0, 1, 1]


# ---------------------------------------------------------------- 2. look-ahead on real data
@needs_data
@pytest.mark.parametrize("path", sorted((REPO / "strategies").glob("*.toml")), ids=lambda p: p.stem)
def test_no_lookahead_real_data(path):
    raw = load_config(path).model_dump()
    raw["sizing"] = {"rule": "none", "model": "har"}            # regime forecasts are exported in C5
    cfg = BacktestConfig.model_validate(raw)
    real = load_hourly()
    cut = pd.Timestamp("2024-01-01", tz="UTC")
    shocked = real.copy()
    shocked.loc[cut:, ["open", "high", "low", "close"]] *= 0.7
    a, b = run_backtest(cfg, real).hourly, run_backtest(cfg, shocked).hourly
    before = a.index < cut
    assert (a.loc[before, "position"] == b.loc[before, "position"]).all()
    assert np.allclose(a.loc[before, "equity"], b.loc[before, "equity"])


# ---------------------------------------------------------------- 3. reconcile with backtesting.py
@needs_data
def test_reconciles_with_backtesting_py():
    from backtesting import Backtest, Strategy

    cfg = load_config(REPO / "strategies" / "ema_cross_20_50.toml")
    ours = run_backtest(cfg)
    m = compute_metrics(ours)

    # backtesting.py closes open trades at the NEXT bar's open, so give it one extra day (Dec 25):
    # its open is the Dec 24 close, where our engine closes. No signal is taken on Dec 25.
    daily = resample(load_hourly(), "1d").loc[:"2024-12-25"]
    data = daily.rename(columns=str.capitalize)
    data.index = data.index.tz_localize(None)
    first_signal_bar = pd.Timestamp("2022-12-31")        # its close (= start) is the first decision of the run
    last_signal_bar = pd.Timestamp("2024-12-24")

    class EmaCross(Strategy):
        def init(self):
            close = pd.Series(self.data.Close)
            self.fast = self.I(lambda: close.ewm(span=20, adjust=False, min_periods=20).mean().to_numpy())
            self.slow = self.I(lambda: close.ewm(span=50, adjust=False, min_periods=50).mean().to_numpy())

        def next(self):
            if not first_signal_bar <= self.data.index[-1] <= last_signal_bar:
                return
            if self.fast[-1] > self.slow[-1] and not self.position.is_long:
                self.buy(size=0.9999)        # exclusive_orders closes any short first
            elif self.fast[-1] < self.slow[-1] and not self.position.is_short:
                self.sell(size=0.9999)

    bt = Backtest(data, EmaCross, cash=1e10, commission=cfg.backtest.fee,
                  exclusive_orders=True, finalize_trades=True)
    s = bt.run()

    our_daily = ours.hourly["equity"].resample("1D").last()
    our_dd_daily = (our_daily / our_daily.cummax() - 1).min()
    their_ret = s["Return [%]"] / 100
    print(f"\nreturn ours {m['total_return']:.4f} vs backtesting.py {their_ret:.4f}; "
          f"trades {m['trades']} vs {s['# Trades']}; win rate {m['win_rate']:.3f} vs {s['Win Rate [%]'] / 100:.3f}; "
          f"max DD (daily) {our_dd_daily:.4f} vs {s['Max. Drawdown [%]'] / 100:.4f}")
    assert m["trades"] == s["# Trades"]
    assert m["win_rate"] == pytest.approx(s["Win Rate [%]"] / 100, abs=1e-9)
    theirs = s._trades
    assert np.allclose(ours.trades["entry_price"], theirs["EntryPrice"], rtol=1e-9)
    assert np.allclose(ours.trades["exit_price"], theirs["ExitPrice"], rtol=1e-6)
    assert list(ours.trades["side"]) == ["long" if size > 0 else "short" for size in theirs["Size"]]
    assert m["total_return"] == pytest.approx(their_ret, abs=0.002)
    assert our_dd_daily == pytest.approx(s["Max. Drawdown [%]"] / 100, abs=0.005)

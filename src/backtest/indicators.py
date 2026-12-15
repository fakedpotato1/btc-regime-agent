"""Backward-looking indicators for the strategy rule language.

Every function uses only the current bar and earlier bars, so no rule built
from them can see the future. Warm-up bars are NaN; a comparison with NaN is
False, so strategies stay flat until their indicators exist.
"""
import numpy as np
import pandas as pd


def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False, min_periods=n).mean()


def sma(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=n).mean()


def _wilder(x: pd.Series, n: int) -> pd.Series:
    # Wilder's smoothing (RSI, ATR): seeded with the simple mean of the first n values,
    # then avg_t = avg_t-1 + (x_t - avg_t-1) / n. Matches the textbook / TA-Lib definition.
    v = x.to_numpy(dtype=float)
    out = np.full(len(v), np.nan)
    valid = np.flatnonzero(~np.isnan(v))
    if len(valid) < n:
        return pd.Series(out, index=x.index)
    seed = valid[n - 1]
    out[seed] = v[valid[:n]].mean()
    for i in range(seed + 1, len(v)):
        out[i] = out[i - 1] if np.isnan(v[i]) else out[i - 1] + (v[i] - out[i - 1]) / n
    return pd.Series(out, index=x.index)


def rsi(x: pd.Series, n: int) -> pd.Series:
    change = x.diff()
    gain = _wilder(change.clip(lower=0), n)
    loss = _wilder(-change.clip(upper=0), n)
    out = 100 - 100 / (1 + gain / loss)
    return out.where(loss != 0, 100.0).where(gain.notna())   # no losses at all -> RSI 100


def true_range(bars: pd.DataFrame) -> pd.Series:
    prev_close = bars["close"].shift(1)
    return pd.concat([bars["high"] - bars["low"],
                      (bars["high"] - prev_close).abs(),
                      (bars["low"] - prev_close).abs()], axis=1).max(axis=1)


def atr(bars: pd.DataFrame, n: int) -> pd.Series:
    return _wilder(true_range(bars), n)


def highest(x: pd.Series, n: int) -> pd.Series:
    # Includes the current bar. For a breakout use prev(highest(high, n), 1).
    return x.rolling(n, min_periods=n).max()


def lowest(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n, min_periods=n).min()


def quantile(x: pd.Series, n: int, q: float) -> pd.Series:
    # Value below which a share q of the last n bars (current one included) lie.
    return x.rolling(n, min_periods=n).quantile(q)


def larger(a, b) -> pd.Series:
    return np.maximum(a, b)


def smaller(a, b) -> pd.Series:
    return np.minimum(a, b)


def prev(x: pd.Series, k: int) -> pd.Series:
    # Value k bars ago. The parser enforces k >= 1, so this never looks forward.
    return x.shift(k)


def macd_line(x: pd.Series, fast: int, slow: int) -> pd.Series:
    return ema(x, fast) - ema(x, slow)


def macd_signal(x: pd.Series, fast: int, slow: int, signal: int) -> pd.Series:
    return ema(macd_line(x, fast, slow), signal)


def macd_hist(x: pd.Series, fast: int, slow: int, signal: int) -> pd.Series:
    return macd_line(x, fast, slow) - macd_signal(x, fast, slow, signal)


def crosses_above(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a > b) & (a.shift(1) <= b.shift(1))


def crosses_below(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a < b) & (a.shift(1) >= b.shift(1))

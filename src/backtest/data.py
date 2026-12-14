"""Market data for the backtester: usable hourly BTCUSDT bars, resampled on demand.

"Usable" follows the phase 1 rules: duplicates from the two raw files removed, and only
complete hours with at least one trade kept (frozen or partial exchange-outage bars dropped).
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RAW_FILES = ("binance_btcusdt_1h_2017_2020.parquet", "binance_btcusdt_1h.parquet")
FORECASTS_FILE = REPO / "data" / "processed" / "regime_forecasts.parquet"
WARMUP_START = "2020-04-01"
OHLCV = ["open", "high", "low", "close", "volume"]
PANDAS_FREQ = {"1h": "1h", "4h": "4h", "1d": "1D"}


@lru_cache(maxsize=2)
def load_hourly(raw_dir: str | None = None) -> pd.DataFrame:
    raw = Path(raw_dir) if raw_dir else REPO / "data" / "raw"
    frames = [pd.read_parquet(raw / f) for f in RAW_FILES]
    h = (pd.concat(frames, ignore_index=True)
           .drop_duplicates("open_time_utc")
           .set_index("open_time_utc").sort_index())
    h = h[h["is_complete_hour"] & (h["number_of_trades"] > 0)]
    return h.loc[WARMUP_START:, OHLCV].astype(float)


def resample(hourly: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """OHLCV bars for '1h', '4h' or '1d', labelled by their start time (UTC)."""
    if timeframe == "1h":
        return hourly
    return (hourly.resample(PANDAS_FREQ[timeframe])
                  .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                  .dropna(subset=["close"]))


def load_forecasts(path: Path = FORECASTS_FILE) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the notebook (Part C) to export the regime forecasts")
    fc = pd.read_parquet(path)
    fc.attrs["vol_target"] = float(fc["vol_target"].iloc[0])
    return fc

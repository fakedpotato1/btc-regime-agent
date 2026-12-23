"""Market data for the backtester: usable hourly BTCUSDT bars, resampled on demand.

"Usable" follows the phase 1 rules: duplicates from the two raw files removed, and only
complete hours with at least one trade kept (frozen or partial exchange-outage bars dropped).

The raw Binance files are only on the maintainer's computer. The app ships PRICES_FILE instead:
the usable hours from WARMUP_START to the end of the raw data, OHLCV only (about 2.6 MB). Backtests
use fixed dates, so this file never needs updating. Rebuild it with export_prices() after new raw data.
"""
from functools import lru_cache
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
RAW_FILES = ("binance_btcusdt_1h_2017_2020.parquet", "binance_btcusdt_1h.parquet")
FORECASTS_FILE = REPO / "data" / "processed" / "regime_forecasts.parquet"
PRICES_FILE = REPO / "data" / "processed" / "btcusdt_1h_usable.parquet"
WARMUP_START = "2020-04-01"
OHLCV = ["open", "high", "low", "close", "volume"]
PANDAS_FREQ = {"1h": "1h", "4h": "4h", "1d": "1D"}


@lru_cache(maxsize=2)
def load_hourly(raw_dir: str | None = None) -> pd.DataFrame:
    """Usable hourly bars from WARMUP_START: from the shipped file, or rebuilt from the raw files if given."""
    if raw_dir is None and PRICES_FILE.exists():
        return pd.read_parquet(PRICES_FILE)
    return _from_raw(Path(raw_dir) if raw_dir else REPO / "data" / "raw")


def export_prices() -> Path:
    """Maintainer step: rebuild the shipped price file from the raw Binance files."""
    _from_raw(REPO / "data" / "raw").to_parquet(PRICES_FILE, compression="zstd")
    return PRICES_FILE


def _from_raw(raw: Path) -> pd.DataFrame:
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

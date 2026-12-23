"""The shipped price file must equal the hours rebuilt from the raw Binance files (maintainer's computer only)."""
import pandas as pd
import pytest

from backtest.data import PRICES_FILE, REPO, WARMUP_START, _from_raw


def test_shipped_prices_cover_the_backtest_period():
    prices = pd.read_parquet(PRICES_FILE)
    assert list(prices.columns) == ["open", "high", "low", "close", "volume"]
    assert prices.index.is_unique and prices.index.is_monotonic_increasing
    assert prices.index.min() == pd.Timestamp(WARMUP_START, tz="UTC") and prices.index.max() >= pd.Timestamp("2026-11-17", tz="UTC")


@pytest.mark.skipif(not (REPO / "data" / "raw" / "binance_btcusdt_1h.parquet").exists(), reason="raw data is local only")
def test_shipped_prices_match_the_raw_files():
    pd.testing.assert_frame_equal(pd.read_parquet(PRICES_FILE), _from_raw(REPO / "data" / "raw"))

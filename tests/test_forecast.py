"""Live forecast: same numbers as the notebook, only the missing days downloaded, safe failures."""
import json

import httpx
import numpy as np
import pandas as pd
import pytest

from backtest.data import FORECASTS_FILE, REPO
from regime import ForecastUnavailable, RegimeForecaster
from regime.forecast import HISTORY_FILE, daily_rv, forecast_table

HOUR_MS = 3_600_000
RAW = REPO / "data" / "raw" / "binance_btcusdt_1h.parquet"


def ts(text):
    return pd.Timestamp(text, tz="UTC")


class FakeBinance:
    """Serves hourly closes in Binance's format, at most 1000 per call, and counts the calls."""

    def __init__(self, close: pd.Series, fail=False):
        self.close, self.fail, self.requests = close, fail, []

    def __call__(self, request):
        if self.fail:
            return httpx.Response(503)
        q = request.url.params
        a, b = (pd.Timestamp(int(q[k]), unit="ms", tz="UTC") for k in ("startTime", "endTime"))
        self.requests.append(a)
        part = self.close.loc[a:b].iloc[: int(q["limit"])]
        return httpx.Response(200, json=[[int(t.timestamp() * 1000), "0", "0", "0", str(c), "1",
                                          int(t.timestamp() * 1000) + HOUR_MS - 1, "0", 5, "0", "0", "0"] for t, c in part.items()])


def forecaster(server, tmp_path, until):
    h = pd.read_csv(HISTORY_FILE)
    h[h["date"] <= until].to_csv(tmp_path / "rv.csv", index=False)
    return RegimeForecaster(tmp_path / "rv.csv", client=httpx.Client(transport=httpx.MockTransport(server)))


@pytest.fixture(scope="module")
def real_close():
    if not RAW.exists():
        pytest.skip("raw price data is local only")
    h = pd.read_parquet(RAW, columns=["open_time_utc", "close"]).set_index("open_time_utc")["close"].sort_index()
    return h.astype(float)


def test_model_reproduces_every_saved_test_forecast():
    h = pd.read_csv(HISTORY_FILE)
    rv = pd.Series(h["rv"].to_numpy(float), index=pd.to_datetime(h["date"], utc=True))
    table = forecast_table(rv, json.loads((REPO / "models" / "har_regime_v1.json").read_text()))
    saved = pd.read_parquet(FORECASTS_FILE).loc["2025-01-01":]         # the final model's predictions
    for c in ("p_calm", "p_normal", "p_turbulent"):
        assert np.allclose(table.loc[saved.index, c], saved[f"har_{c}"], atol=1e-9)
    assert np.allclose(table.loc[saved.index, "vol_forecast"], saved["har_vol"], atol=1e-9)


def test_top_up_downloads_only_the_gap_and_matches(real_close, tmp_path):
    server = FakeBinance(real_close)
    f = forecaster(server, tmp_path, "2026-09-01")
    out = f.forecast(ts("2026-11-17 09:30"))                            # 76 missing days
    assert server.requests[0] == ts("2026-09-01 23:00") and len(server.requests) == 2
    saved = pd.read_parquet(FORECASTS_FILE).loc["2026-11-16"]
    assert out["data_until"] == "2026-11-16" and (out["forecast_from"], out["forecast_to"]) == ("2026-11-17", "2026-11-23")
    assert out["har"]["turbulent"] == pytest.approx(saved["har_p_turbulent"], abs=1e-4)
    assert out["persistence"]["turbulent"] == pytest.approx(saved["persistence_p_turbulent"], abs=1e-4)
    assert out["warning"] is None
    assert out["har"]["call"] == max(("calm", "normal", "turbulent"), key=out["har"].get)      # most likely regime
    json.dumps(out, allow_nan=False)
    f.forecast(ts("2026-11-17 18:00"))                                   # same day again: no new download
    assert len(server.requests) == 2


def test_today_never_leaks_in(real_close, tmp_path):
    crash = real_close.copy()
    crash.loc["2026-11-17"] *= 0.5                                       # today, still unfinished
    a = forecaster(FakeBinance(real_close), tmp_path, "2026-11-10").forecast(ts("2026-11-17 23:00"))
    b = forecaster(FakeBinance(crash), tmp_path, "2026-11-10").forecast(ts("2026-11-17 23:00"))
    assert a == b


def test_feed_down_warns_then_refuses(tmp_path):
    f = forecaster(FakeBinance(pd.Series(dtype=float), fail=True), tmp_path, "2026-11-15")
    out = f.forecast(ts("2026-11-17 01:00"))                             # one day behind: usable, with a warning
    assert out["data_until"] == "2026-11-15" and "could not be downloaded" in out["warning"]
    with pytest.raises(ForecastUnavailable, match="2026-11-15"):
        f.forecast(ts("2026-11-25 01:00"))


def test_latest_day_not_published_yet_is_retried(real_close, tmp_path):
    late = forecaster(FakeBinance(real_close.loc[:"2026-11-15 23:00"]), tmp_path, "2026-11-10")
    assert late.forecast(ts("2026-11-17 00:01"))["data_until"] == "2026-11-15"
    late.client = httpx.Client(transport=httpx.MockTransport(FakeBinance(real_close)))
    assert late.forecast(ts("2026-11-17 01:00"))["data_until"] == "2026-11-16"


def test_daily_rv_by_hand():
    hours = pd.date_range("2023-01-01 23:00", "2023-01-03 23:00", freq="h", tz="UTC")
    close = pd.Series(100 * np.exp(0.01 * (np.arange(len(hours)) % 2)), index=hours)     # every return is +-1%
    both = daily_rv(close.to_frame("close"), ts("2023-01-02"), ts("2023-01-03"))
    assert np.allclose(both, 24 * 0.01 ** 2)
    gaps = close.drop(close.loc["2023-01-03 00:00":"2023-01-03 04:00"].index)            # 19 usable hours left
    assert np.isnan(daily_rv(gaps.to_frame("close"), ts("2023-01-02"), ts("2023-01-03")).iloc[1])

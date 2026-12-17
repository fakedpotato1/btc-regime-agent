"""Next week's regime, computed from the frozen HAR model and fresh hourly prices.

Nothing is trained here. The model is four coefficients and a sigma (models/har_regime_v1.json).
  * HAR itself needs 30 days of daily volatility (RV).
  * Calling that forecast calm / normal / turbulent needs the trailing-365-day cut-offs.
So the app ships a small file of past daily RV and downloads only the days after it ends.
The definitions repeat the notebook (steps 2c-4 and B8); tests check they give the same numbers.
"""
import json
import math
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
MODEL_FILE = REPO / "models" / "har_regime_v1.json"
HISTORY_FILE = REPO / "data" / "processed" / "btc_daily_rv.csv"
KLINES_URL = "https://data-api.binance.vision/api/v3/klines"      # public market data, no key
HOUR, DAY = pd.Timedelta("1h"), pd.Timedelta("1D")
HOUR_MS = 3_600_000
MIN_USABLE_HOURS = 20
MAX_STALE_DAYS = 2          # if prices cannot be refreshed, an older forecast is refused
NAMES = ("calm", "normal", "turbulent")
CALL_NOTE = ("The call is HAR's most likely regime. In the 2025-26 test it caught 76% of turbulent weeks, "
             "but 54% of its turbulent calls were false alarms, and it can change from day to day.")


class ForecastUnavailable(RuntimeError):
    """No trustworthy forecast can be made. The message is safe to show to a user."""


def fetch_hourly(start: pd.Timestamp, end: pd.Timestamp, client: httpx.Client) -> pd.DataFrame:
    """Hourly BTCUSDT bars with start <= open time < end. Unusable hours are dropped."""
    cursor, stop, rows = int(start.timestamp() * 1000), int(end.timestamp() * 1000), []
    while cursor < stop:
        r = client.get(KLINES_URL, params={"symbol": "BTCUSDT", "interval": "1h", "limit": 1000,
                                           "startTime": cursor, "endTime": stop - 1})
        r.raise_for_status()
        page = r.json()
        if not page:
            break
        rows += page
        cursor = int(page[-1][0]) + HOUR_MS
    # kline fields: 0 open time, 4 close, 6 close time, 8 number of trades
    rows = [(k[0], float(k[4])) for k in rows if int(k[8]) > 0 and int(k[6]) - int(k[0]) == HOUR_MS - 1]
    index = pd.to_datetime([t for t, _ in rows], unit="ms", utc=True)
    return pd.DataFrame({"close": [c for _, c in rows]}, index=index)


def daily_rv(hourly: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp) -> pd.Series:
    """Daily RV = 24 x mean squared hourly log return, for first..last (UTC days)."""
    hours = pd.date_range(first - HOUR, last + DAY - HOUR, freq="h")
    close = hourly["close"].reindex(hours)                # a missing hour is NaN, so no return spans a gap
    r2 = np.log(close).diff() ** 2
    day = hours.floor("D")
    rv = 24 * r2.groupby(day).mean()
    usable = close.notna().groupby(day).sum()
    return rv.where(usable >= MIN_USABLE_HOURS).loc[first:last]


def forecast_table(rv: pd.Series, card: dict) -> pd.DataFrame:
    """One row per day: HAR probabilities for the NEXT 7 days, cut-offs and the current regime."""
    rv = rv.asfreq("D")
    week = rv.rolling(7, min_periods=6).mean()
    month = rv.rolling(30, min_periods=27).mean()
    c1 = week.rolling(365, min_periods=350).quantile(1 / 3)
    c2 = week.rolling(365, min_periods=350).quantile(2 / 3)
    b, sigma = card["har"]["coefficients"], card["har"]["sigma"]
    y_hat = (b["intercept"] + b["log_rv_d"] * np.log(rv) + b["log_rv_w"] * np.log(week)
             + b["log_rv_m"] * np.log(month))
    cdf = lambda z: z.map(lambda v: 0.5 * (1 + math.erf(v / math.sqrt(2))), na_action="ignore")
    p_calm = cdf((np.log(c1) - y_hat) / sigma)
    p_turb = 1 - cdf((np.log(c2) - y_hat) / sigma)
    now = pd.Series(np.select([week < c1, week > c2], [0, 2], default=1), index=rv.index)
    out = pd.DataFrame({"p_calm": p_calm, "p_normal": 1 - p_calm - p_turb, "p_turbulent": p_turb,
                        "regime_now": now, "vol_now": np.sqrt(365 * week),
                        "vol_forecast": np.sqrt(365 * np.exp(y_hat))})
    return out[p_calm.notna() & p_turb.notna()]


class RegimeForecaster:
    """Holds the daily RV history in memory and tops it up when a forecast is requested."""

    def __init__(self, history_file=HISTORY_FILE, model_file=MODEL_FILE, client: httpx.Client | None = None):
        self.card = json.loads(Path(model_file).read_text(encoding="utf-8"))
        h = pd.read_csv(history_file)
        self.rv = pd.Series(h["rv"].to_numpy(float), index=pd.to_datetime(h["date"], utc=True)).asfreq("D")
        self.client = client or httpx.Client(timeout=15)

    def refresh(self, now: pd.Timestamp) -> int:
        """Download only the completed UTC days that are missing. Returns how many were added."""
        first, last = self.rv.index[-1] + DAY, now.floor("D") - DAY
        if first > last:
            return 0
        new = daily_rv(fetch_hourly(first - HOUR, last + DAY, self.client), first, last)
        while len(new) and np.isnan(new.iloc[-1]):        # latest day not published yet: try again next time
            new = new.iloc[:-1]
        if len(new):
            self.rv = pd.concat([self.rv, new]).asfreq("D")
        return len(new)

    def forecast(self, now: pd.Timestamp | None = None) -> dict:
        """JSON-ready forecast for the 7 days after the last completed UTC day."""
        now = pd.Timestamp.now(tz="UTC") if now is None else now
        warning = None
        try:
            self.refresh(now)
        except (httpx.HTTPError, ValueError) as e:
            warning = f"Fresh prices could not be downloaded ({type(e).__name__})."
        table = forecast_table(self.rv, self.card)
        day = table.index[-1]
        behind = (now.floor("D") - DAY - day).days
        if behind > MAX_STALE_DAYS:
            raise ForecastUnavailable(f"The latest usable price data ends on {day.date()}, {behind} days behind. "
                                      f"{warning or 'The price feed returned no newer complete days.'}")
        if behind > 0:
            warning = f"{warning or ''} This forecast uses data up to {day.date()}.".strip()
        row, now_name = table.iloc[-1], NAMES[int(table["regime_now"].iloc[-1])]
        call = max(NAMES, key=lambda n: row[f"p_{n}"])                  # plan section 8, amendment 2
        return {
            "data_until": str(day.date()),
            "forecast_from": str((day + DAY).date()), "forecast_to": str((day + 7 * DAY).date()),
            "current_regime": now_name,
            "har": {"call": call, **{n: round(float(row[f"p_{n}"]), 4) for n in NAMES}},
            "persistence": {n: round(v, 4) for n, v in self.card["persistence_table"][now_name].items()},
            "volatility": {"last_7_days": round(float(row["vol_now"]), 4),
                           "har_forecast": round(float(row["vol_forecast"]), 4)},
            "model": {"name": self.card["name"], "version": self.card["version"]},
            "call_note": CALL_NOTE,
            "disclaimer": self.card["evaluation"]["app_disclaimer"],
            "warning": warning,
        }

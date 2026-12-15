"""Regime sizing rules (plan section 7): turn daily regime forecasts into a position multiplier.

Timing: the forecast for day t is made at its close (00:00 UTC of day t+1), so its
multiplier applies to the 24 hours of day t+1. `hourly_multiplier` does that shift.

The forecasts table is indexed by day (UTC midnight) and holds, for each model m in
{"har", "persistence"}: m_p_calm, m_p_normal, m_p_turbulent (probabilities for the next
7 days) and m_vol (forecast annualised volatility); plus "y", the realised regime (oracle
only). Its attrs["vol_target"] holds rule D's fixed target volatility.
"""
import numpy as np
import pandas as pd

HYST_ENTER, HYST_EXIT = 0.60, 0.40     # same bands as the phase 2 champion (plan section 6)
CALM, TURBULENT = 0, 2


def hysteresis_calls(p: pd.DataFrame) -> pd.Series:
    """Hard calls with hysteresis: turbulent once P(turbulent) > 0.60, until it drops below 0.40;
    otherwise the more likely of calm (0) and normal (1)."""
    calls, in_turb = np.empty(len(p), dtype=int), False
    for i, (pc, pn, pt) in enumerate(p.to_numpy()):
        in_turb = pt > HYST_ENTER if not in_turb else pt >= HYST_EXIT
        calls[i] = TURBULENT if in_turb else (0 if pc >= pn else 1)
    return pd.Series(calls, index=p.index)


def daily_multiplier(rule: str, model: str, fc: pd.DataFrame) -> pd.Series:
    """Multiplier in [0, 1] decided at the close of each forecast day."""
    if rule == "none":
        return pd.Series(1.0, index=fc.index)
    if model == "oracle":                                   # perfect-forecast reference, rule A only
        return pd.Series(np.where(fc["y"] == TURBULENT, 0.5, 1.0), index=fc.index)
    p = fc[[f"{model}_p_calm", f"{model}_p_normal", f"{model}_p_turbulent"]]
    p.columns = ["calm", "normal", "turbulent"]
    if rule == "A":
        return pd.Series(np.where(hysteresis_calls(p) == TURBULENT, 0.5, 1.0), index=fc.index)
    if rule == "B":
        return 1.0 - p["turbulent"]
    if rule == "C":
        return p["calm"] + 0.5 * p["normal"] + 0.25 * p["turbulent"]
    if rule == "D":
        return (fc.attrs["vol_target"] / fc[f"{model}_vol"]).clip(upper=1.0)
    # E-G: trend-friendly mirrors of A-C, smaller when calm is likely (plan section 7, amendment 1)
    if rule == "E":
        return pd.Series(np.where(hysteresis_calls(p) == CALM, 0.5, 1.0), index=fc.index)
    if rule == "F":
        return 1.0 - p["calm"]
    if rule == "G":
        return 0.25 * p["calm"] + 0.5 * p["normal"] + p["turbulent"]
    raise ValueError(f"unknown sizing rule {rule!r}")


MAX_FORECAST_GAP_DAYS = 7


def hourly_multiplier(daily: pd.Series, hours: pd.DatetimeIndex) -> np.ndarray:
    """Map each hour to the multiplier decided at the close of the PREVIOUS day.

    A day without a forecast (a dropped day in the common evaluation set) keeps the last
    decision, as a live user would; gaps longer than 7 days are an error."""
    shifted = daily.copy()
    shifted.index = shifted.index + pd.Timedelta(days=1)      # day t's forecast governs day t+1
    calendar = pd.date_range(shifted.index.min(), shifted.index.max(), freq="D")
    shifted = shifted.reindex(calendar).ffill(limit=MAX_FORECAST_GAP_DAYS)
    out = shifted.reindex(hours.floor("D")).to_numpy(dtype=float)
    if np.isnan(out).any():
        missing = hours[np.isnan(out)].floor("D").unique()[:3]
        raise ValueError(f"no regime forecast for the day before {list(missing.date)}")
    return out

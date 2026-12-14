"""Performance metrics, regime breakdown and the Sharpe-difference bootstrap (plan section 7).

Return-based metrics use DAILY returns (the hourly equity sampled at each day's last hour),
annualised with 365 days and a zero risk-free rate. Trade metrics use the engine's trade list.
"""
import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365
REGIME_NAMES = {0: "calm", 1: "normal", 2: "turbulent"}


def daily_returns(equity: pd.Series) -> pd.Series:
    """Daily simple returns; the first day is measured from a starting equity of 1."""
    daily = equity.resample("1D").last().dropna()
    return daily.pct_change().fillna(daily.iloc[0] - 1.0)


def drawdown_spells(equity: pd.Series) -> pd.Series:
    """Length in days of each underwater spell (peak -> recovery, or -> end if still underwater)."""
    daily = equity.resample("1D").last().dropna()
    under = (daily / daily.cummax() - 1) < 0
    spell_id = (under != under.shift()).cumsum()
    lengths = under.groupby(spell_id).sum()
    return lengths[lengths > 0].astype(int)


def return_metrics(equity: pd.Series, prefix: str = "") -> dict:
    r = daily_returns(equity)
    years = len(r) / DAYS_PER_YEAR
    total = equity.iloc[-1] - 1.0
    cagr = (1 + total) ** (1 / years) - 1 if total > -1 else -1.0
    vol = r.std(ddof=1) * np.sqrt(DAYS_PER_YEAR)
    downside = np.sqrt((np.minimum(r, 0) ** 2).mean()) * np.sqrt(DAYS_PER_YEAR)
    dd = (equity / equity.cummax() - 1).min()
    spells = drawdown_spells(equity)
    out = {
        "total_return": total, "cagr": cagr, "volatility": vol,
        "sharpe": r.mean() * DAYS_PER_YEAR / vol if vol > 0 else np.nan,
        "sortino": r.mean() * DAYS_PER_YEAR / downside if downside > 0 else np.nan,
        "max_drawdown": dd, "calmar": cagr / -dd if dd < 0 else np.nan,
        "max_drawdown_days": int(spells.max()) if len(spells) else 0,
        "avg_drawdown_days": float(spells.mean()) if len(spells) else 0.0,
    }
    return {prefix + k: v for k, v in out.items()}


def trade_metrics(trades: pd.DataFrame) -> dict:
    n = len(trades)
    if n == 0:
        return {"trades": 0, "win_rate": np.nan, "profit_factor": np.nan, "expectancy": np.nan,
                "avg_win": np.nan, "avg_loss": np.nan, "best_trade": np.nan, "worst_trade": np.nan,
                "avg_holding_hours": np.nan, "long_trades": 0, "short_trades": 0}
    ret = trades["return"]
    wins, losses = ret[ret > 0], ret[ret <= 0]
    hold = (pd.to_datetime(trades["exit_time"]) - pd.to_datetime(trades["entry_time"])).dt.total_seconds() / 3600
    return {
        "trades": n, "win_rate": len(wins) / n,
        "profit_factor": wins.sum() / -losses.sum() if losses.sum() < 0 else np.inf,
        "expectancy": ret.mean(),                               # average net return per trade
        "avg_win": wins.mean() if len(wins) else np.nan, "avg_loss": losses.mean() if len(losses) else np.nan,
        "best_trade": ret.max(), "worst_trade": ret.min(),
        "avg_holding_hours": hold.mean(),
        "long_trades": int((trades["side"] == "long").sum()), "short_trades": int((trades["side"] == "short").sum()),
    }


def compute_metrics(result) -> dict:
    """All headline metrics for one BacktestResult: net, gross, trades, costs and the benchmark."""
    h = result.hourly
    years = len(daily_returns(h["equity"])) / DAYS_PER_YEAR
    m = {**return_metrics(h["equity"]), **return_metrics(h["gross_equity"], "gross_"),
         **trade_metrics(result.trades)}
    pos = h["position"]
    m.update({
        "exposure": float((pos != 0).mean()),                   # share of hours with a position
        "avg_abs_position": float(pos.abs().mean()),
        "turnover_per_year": float(pos.diff().abs().fillna(pos.abs()).sum() / years),
        "fees_paid": float(h["fee_paid"].iloc[-1]),             # sum of fees as a fraction of equity
        **return_metrics(h["benchmark"], "benchmark_"),
    })
    result.metrics = m
    return m


def regime_breakdown(result, calls: pd.Series) -> pd.DataFrame:
    """Strategy daily returns split by the regime call that governed each day.

    `calls` is indexed by forecast day t (0/1/2); day t's call governs day t+1, exactly as
    in the engine. Pass the hysteresis calls for 'predicted' or the realised y for the oracle."""
    r = daily_returns(result.hourly["equity"])
    governing = calls.copy()
    governing.index = governing.index + pd.Timedelta(days=1)
    g = governing.reindex(r.index).ffill(limit=7)
    rows = {}
    for k, name in REGIME_NAMES.items():
        x = r[g == k]
        vol = x.std(ddof=1) * np.sqrt(DAYS_PER_YEAR) if len(x) > 1 else np.nan
        rows[name] = {"days": len(x), "share_of_days": len(x) / len(r),
                      "ann_return": x.mean() * DAYS_PER_YEAR if len(x) else np.nan, "ann_volatility": vol,
                      "sharpe": x.mean() * DAYS_PER_YEAR / vol if vol and vol > 0 else np.nan,
                      "hit_rate": (x > 0).mean() if len(x) else np.nan,
                      "worst_day": x.min() if len(x) else np.nan}
    return pd.DataFrame(rows).T


def sharpe(r: np.ndarray) -> float:
    sd = r.std(ddof=1)
    return r.mean() / sd * np.sqrt(DAYS_PER_YEAR) if sd > 0 else np.nan


def sharpe_diff_ci(r_a: pd.Series, r_b: pd.Series, block: int = 30, n_boot: int = 2000,
                   seed: int = 42, level: float = 0.95) -> dict:
    """Circular block bootstrap of Sharpe(a) - Sharpe(b) on paired daily returns."""
    both = pd.concat([r_a, r_b], axis=1, join="inner").to_numpy()
    n = len(both)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n, n_blocks)
        idx = (starts[:, None] + np.arange(block)).ravel()[:n] % n
        s = both[idx]
        diffs[b] = sharpe(s[:, 0]) - sharpe(s[:, 1])
    lo, hi = np.quantile(diffs, [(1 - level) / 2, (1 + level) / 2])
    return {"diff": sharpe(both[:, 0]) - sharpe(both[:, 1]), "ci_low": float(lo), "ci_high": float(hi),
            "block_days": block, "n_boot": n_boot, "seed": seed}

"""Write the daily RV history that ships with the app (run after the notebook; needs data/processed).
Usage, from the repo root: python scripts/export_daily_rv.py"""
from pathlib import Path

import pandas as pd

folder = Path(__file__).resolve().parents[1] / "data" / "processed"
rv = pd.read_parquet(folder / "btc_daily_regime.parquet")["rv"]
out = pd.DataFrame({"date": rv.index.strftime("%Y-%m-%d"), "rv": rv.to_numpy()})
out.to_csv(folder / "btc_daily_rv.csv", index=False, lineterminator="\n")
print(f"{len(out)} days, {out['date'].iloc[0]} to {out['date'].iloc[-1]}")

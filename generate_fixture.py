from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(2718)
rows = []
for market, base in [("Harbor", 560), ("Canyon", 380)]:
    for i, date in enumerate(pd.date_range("2026-01-01", periods=210)):
        demand = max(
            0,
            base
            + 1.1 * i
            + 80 * np.sin(date.dayofweek * 2 * np.pi / 7)
            + rng.normal(0, 24),
        )
        rows.append(
            dict(date=str(date.date()), market=market, demand_hours=round(demand, 2))
        )
Path("fixtures").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv("fixtures/fleet_daily.csv", index=False)

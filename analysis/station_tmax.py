"""How often the daily maximum temperature passes 38 degC in July and August at the Constantine airport station.

Source: NOAA Global Surface Summary of the Day (GSOD), station 604190-99999 (Mohamed Boudiaf International), 2015-2025.
Used only for the description of the climate. Writes results/station_tmax.json.

usage (from the project folder):  python analysis/station_tmax.py
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/{}/60419099999.csv"
YEARS = range(2015, 2026)


def main():
    parts = []
    for y in YEARS:
        r = requests.get(URL.format(y), timeout=60)
        r.raise_for_status()
        parts.append(pd.read_csv(io.StringIO(r.text), usecols=["DATE", "NAME", "MAX"]))
    d = pd.concat(parts)
    d["DATE"] = pd.to_datetime(d["DATE"])
    d = d[(d["MAX"] < 900) & d["DATE"].dt.month.isin([7, 8])]
    tmax = (d["MAX"] - 32) / 1.8
    out = {"station": d["NAME"].iloc[0], "years": f"{YEARS[0]}-{YEARS[-1]}", "days": int(len(d)),
           "days_possible": 62 * len(YEARS), "last_day": str(d["DATE"].max().date()),
           "mean_max": float(tmax.mean()), "share_above_38_pct": float((tmax > 38).mean() * 100)}
    (ROOT / "results" / "station_tmax.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

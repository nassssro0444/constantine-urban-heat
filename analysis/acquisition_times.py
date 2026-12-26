"""Hour of the Landsat acquisitions used in the study, and position of the sun at that moment.

Reads data/interim/landsat_scenes.csv (written by pipeline/p02_landsat.py) and looks every kept scene up in the
public Planetary Computer catalogue. Writes results/acquisition_times.json. Algeria is at UTC+1 all year.

usage (from the project folder):  python analysis/acquisition_times.py
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://planetarycomputer.microsoft.com/api/stac/v1/search"


def main():
    t = pd.read_csv(ROOT / "data" / "interim" / "landsat_scenes.csv")
    t = t[t["kept"].astype(str) == "True"]
    ids = [i for x in t["ids"] for i in x.split()]
    items = {}
    for k in range(0, len(ids), 50):
        r = requests.post(URL, json={"collections": ["landsat-c2-l2"], "ids": ids[k:k + 50], "limit": 100}, timeout=60)
        r.raise_for_status()
        for f in r.json()["features"]:
            items[f["id"]] = f["properties"]
    missing = [i for i in ids if i not in items]
    if missing:
        raise SystemExit(f"{len(missing)} scenes not found in the catalogue: {missing[:3]}")
    when = [datetime.fromisoformat(items[i]["datetime"].replace("Z", "+00:00")) for i in ids]
    clock = sorted((x + timedelta(hours=1)).strftime("%H:%M") for x in when)
    sun = [float(items[i]["view:sun_elevation"]) for i in ids]
    azimuth = [float(items[x.split()[0]]["view:sun_azimuth"]) for x in t["ids"]]                 # one scene per acquisition
    out = {"acquisitions": int(len(t)), "scenes": len(ids), "local_time_first": clock[0], "local_time_last": clock[-1],
           "local_time_median": clock[len(clock) // 2], "sun_elevation_min": min(sun), "sun_elevation_max": max(sun),
           "sun_azimuth_min": min(azimuth), "sun_azimuth_max": max(azimuth), "sun_azimuth_mean": sum(azimuth) / len(azimuth)}
    (ROOT / "results" / "acquisition_times.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

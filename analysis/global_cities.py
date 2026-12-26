"""Does LST rise or fall with building volume in the cities of the region? A look at the open data of a study of 1,480 cities.

Source: J. Hu (2026), Zenodo, https://doi.org/10.5281/zenodo.22281441 (CC BY 4.0), file city_analysis_core.csv, the city table of
Hu et al. (2026), https://doi.org/10.1021/acs.est.6c09652. Its column BVR_10 is the change of LST in the hottest month (2020, 1 km
cells, within one city) for a 10% difference in building volume density. Here we only count its sign, by country and by climate.
Used for one sentence of the Discussion. Writes results/global_cities.json.

usage (from the project folder):  python analysis/global_cities.py
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = "https://zenodo.org/api/records/22281441/files/city_analysis_core.csv/content"
MD5 = "6cdf86c50621168817b41a24b62f2e74"                     # as given on the page of the record
REGION = ["Algeria", "Morocco", "Tunisia", "Libya"]


def signs(d: pd.DataFrame) -> dict:
    return {"cities": int(len(d)), "rises": int((d["BVR_10"] > 0).sum()), "falls": int((d["BVR_10"] < 0).sum()),
            "median_deg_c_per_10_pct": round(float(d["BVR_10"].median()), 4)}


def main():
    r = requests.get(URL, timeout=60)
    r.raise_for_status()
    if hashlib.md5(r.content).hexdigest() != MD5:
        raise SystemExit("The table is not the version used for the article.")
    d = pd.read_csv(io.BytesIO(r.content))
    if d["BVR_10"].isna().any() or d["UID"].duplicated().any():
        raise SystemExit("The table is not as expected.")
    region = d[d["Country"].isin(REGION)]
    ours = pd.read_csv(ROOT / "data" / "grid.csv", usecols=["ELEV"])["ELEV"]
    algeria = d[d["Country"] == "Algeria"].sort_values("population", ascending=False)
    # the table gives no names: the mean altitude shows that no Algerian city in it is Constantine
    if algeria["mean_terrain_mean_m"].max() > ours.min():
        raise SystemExit("One of the Algerian cities could be Constantine: look at the table.")
    out = {"source": "https://doi.org/10.5281/zenodo.22281441", "all": signs(d), "region": signs(region),
           "by_country": {c: signs(d[d["Country"] == c]) for c in REGION},
           "by_climate": {c: signs(g) for c, g in d.groupby("climate_label")},
           "algerian_cities": [{"population": int(p), "mean_altitude_m": round(float(z)), "deg_c_per_10_pct": round(float(b), 4)}
                               for p, z, b in algeria[["population", "mean_terrain_mean_m", "BVR_10"]].itertuples(index=False)],
           "altitude_of_the_commune_min_mean_m": [round(float(ours.min())), round(float(ours.mean()))]}
    (ROOT / "results" / "global_cities.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

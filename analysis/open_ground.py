"""What the class "open ground" contains: how much of it is crossed by a mapped street or lies near the airfield, and
whether the comparison of the urban forms changes when those pixels are left out.

Reads data/grid.csv, data/interim/osm_streets.geojson and data/interim/osm_places.geojson.
Writes results/open_ground.json.

usage (from the project folder):  python analysis/open_ground.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
FOOT = {"footway", "steps", "pedestrian"}
RADIUS = 1500.0                                                       # m around the airfield point: runways and aprons


def main():
    g = pd.read_csv(ROOT / "data" / "grid.csv")
    form = np.select([g.HW > 0.5, g.HW > 0, g.NDVI > 0.4], ["dense", "built", "vegetated"], "open")
    utm = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True).transform

    def project(geom):
        return shapely.transform(geom, lambda c: np.column_stack(utm(c[:, 0], c[:, 1])))
    streets = [project(shapely.geometry.shape(f["geometry"])) for f in
               json.loads((INTERIM / "osm_streets.geojson").read_text(encoding="utf-8"))["features"]
               if f["properties"]["highway"] not in FOOT]
    tree = shapely.STRtree(streets)
    cells = shapely.box(g.x - 15, g.y - 15, g.x + 15, g.y + 15)
    street = np.zeros(len(g), bool)
    street[np.unique(tree.query(cells, predicate="intersects")[0])] = True
    air = [f for f in json.loads((INTERIM / "osm_places.geojson").read_text(encoding="utf-8"))["features"]
           if f["properties"]["kind"] == "aerodrome"]
    ax, ay = utm(*air[0]["geometry"]["coordinates"])
    near = np.hypot(g.x - ax, g.y - ay) <= RADIUS

    is_open = form == "open"
    left = is_open & ~street & ~near
    out = {
        "open_pixels": int(is_open.sum()),
        "open_with_street_pct": float(100 * street[is_open].mean()),
        "open_near_airfield_pct": float(100 * near[is_open].mean()),
        "open_street_or_airfield_pct": float(100 * (street | near)[is_open].mean()),
        "lst": {"open": float(g.LST[is_open].mean()),
                "open_with_street": float(g.LST[is_open & street].mean()),
                "open_near_airfield": float(g.LST[is_open & near].mean()),
                "open_without_street_or_airfield": float(g.LST[left].mean()),
                "built": float(g.LST[form == "built"].mean()), "dense": float(g.LST[form == "dense"].mean())},
        "hottest_tenth_street_or_airfield_pct": float(100 * (street | near)[g.LST >= g.LST.quantile(0.9)].mean()),
        "airfields": len(air), "radius_m": RADIUS,
    }
    (ROOT / "results" / "open_ground.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

"""Step 4a. Building footprints and heights.

Footprints: all OpenStreetMap buildings, plus Google Open Buildings v3 footprints (confidence >= 0.70) that do not
overlap an OpenStreetMap footprint by half or more of their area.
Heights, in this order: OpenStreetMap 'height' tag; 'building:levels' x 3 m; the GHSL average net building height of
the 100 m cell that contains the footprint centroid (GHS-BUILT-H R2023A, 2018); a 6 m default where GHSL has no value.

Writes data/interim/buildings_utm.geojson (UTM 32N) and buildings_summary_sources.json.
"""
from __future__ import annotations

import glob
import gzip
import json

import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from shapely import wkt
from shapely.ops import transform as shp_transform
from shapely.strtree import STRtree

from common import CRS, INTERIM, RAW, save_json

OB_FILE = RAW / "openbuildings" / "12f_buildings.csv.gz"
OB_MIN_CONF = 0.70
DEFAULT_H = 6.0


def main():
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform
    commune = shapely.geometry.shape(json.loads((INTERIM / "commune_utm.geojson").read_text(encoding="utf-8"))
                                     ["features"][0]["geometry"])
    area_buf = commune.buffer(400)
    to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform
    lon0, lat0, lon1, lat1 = shp_transform(to_ll, area_buf).bounds

    osm = []
    for f in json.loads((INTERIM / "osm_buildings.geojson").read_text(encoding="utf-8"))["features"]:
        g = shp_transform(to_utm, shapely.geometry.shape(f["geometry"]))
        if not g.is_valid:
            g = g.buffer(0)
        if g.is_empty or not area_buf.intersects(g):
            continue
        p = f["properties"]
        how = p["how"] if p["how"] != "default 6 m" else None          # decided below (GHSL or default)
        osm.append({"geom": g, "height": p["height"] if how else None, "how": how, "source": "OpenStreetMap"})
    print(f"OpenStreetMap footprints near the commune: {len(osm)}")

    ob = []
    with gzip.open(OB_FILE, "rt", encoding="utf-8") as fh:
        for chunk in pd.read_csv(fh, chunksize=500_000, usecols=["latitude", "longitude", "confidence", "geometry"]):
            sel = chunk[(chunk.latitude.between(lat0, lat1)) & (chunk.longitude.between(lon0, lon1))
                        & (chunk.confidence >= OB_MIN_CONF)]
            for gw in sel.geometry:
                g = shp_transform(to_utm, wkt.loads(gw))
                if not g.is_valid:
                    g = g.buffer(0)
                if not g.is_empty and area_buf.intersects(g):
                    ob.append(g)
    print(f"Open Buildings footprints (confidence >= {OB_MIN_CONF}) near the commune: {len(ob)}")

    tree = STRtree([b["geom"] for b in osm])
    added = 0
    for g in ob:
        hits = tree.query(g)
        overlap = sum(g.intersection(osm[i]["geom"]).area for i in hits) if len(hits) else 0.0
        if overlap < 0.5 * g.area:
            osm.append({"geom": g, "height": None, "how": None, "source": "Open Buildings"})
            added += 1
    print(f"added {added} Open Buildings footprints not mapped in OpenStreetMap")

    tif = glob.glob(str(RAW / "ghsl" / "*ANBH*.tif"))[0]
    with rasterio.open(tif) as src:
        to_moll = Transformer.from_crs(CRS, src.crs, always_xy=True).transform
        pts = [to_moll(*b["geom"].centroid.coords[0]) for b in osm if b["how"] is None]
        vals = np.array([v[0] for v in src.sample(pts)]) if pts else np.array([])
    k = 0
    for b in osm:
        if b["how"] is None:
            v = float(vals[k]); k += 1
            if np.isfinite(v) and v > 0:
                b["height"], b["how"] = max(v, 3.0), "GHSL 100 m"
            else:
                b["height"], b["how"] = DEFAULT_H, "default 6 m"

    feats = [{"type": "Feature", "geometry": shapely.geometry.mapping(b["geom"]),
              "properties": {"height": round(b["height"], 2), "how": b["how"], "source": b["source"]}} for b in osm]
    (INTERIM / "buildings_utm.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats}),
                                                    encoding="utf-8")
    inc = [b for b in osm if commune.contains(b["geom"].representative_point())]
    n = len(inc)
    tab = pd.DataFrame([{"source": b["source"], "how": b["how"], "area": b["geom"].area} for b in inc])
    summ = {"buildings_in_commune": n,
            "by_source": tab["source"].value_counts().to_dict(),
            "by_height_method": tab["how"].value_counts().to_dict(),
            "pct_by_height_method": (tab["how"].value_counts() / n * 100).round(1).to_dict(),
            "footprint_km2_by_source": (tab.groupby("source")["area"].sum() / 1e6).round(3).to_dict()}
    save_json(summ, INTERIM / "buildings_summary_sources.json")
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

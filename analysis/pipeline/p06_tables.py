"""Step 6. Assemble the pixel tables for analysis/revision_analyses.py and the data macros for the paper.

grid.csv   every 30 m pixel of the commune with at least MIN_OBS clear summer observations and all values present
sample.csv 6000 pixels drawn from grid.csv, stratified by NDVI quintile (1200 per quintile), seed 42
paper/generated/numbers_pipeline.tex   \\renewcommand for the data-description macros (scenes, area, heights...)
"""
from __future__ import annotations

import json
import platform

import numpy as np
import pandas as pd

from common import DATA, INTERIM, OSM_DATE, RES, ROOT, SEED, commune_mask, grid, load_json, read_tif, save_json

MIN_OBS = 10
N_SAMPLE = 6000
NDVI_SOIL, NDVI_VEG = 0.05, 0.70
def casbah_point():
    """Centre of the city: centroid of the old city polygon ('Vieille ville', OpenStreetMap)."""
    import shapely
    feats = json.loads((INTERIM / "osm_named.geojson").read_text(encoding="utf-8"))["features"]
    hits = [f for f in feats if f["geometry"]["type"] in ("Polygon", "MultiPolygon")
            and "vieille ville" in (f["properties"].get("name", "") + " " + f["properties"].get("name_fr", "")).lower()]
    if len(hits) != 1:
        raise SystemExit(f"expected one 'Vieille ville' polygon in osm_named.geojson, found {len(hits)}")
    g = shapely.geometry.shape(hits[0]["geometry"]).centroid
    return (g.x, g.y), hits[0]["properties"].get("name_fr") or hits[0]["properties"].get("name"), hits[0]["properties"]["id"]


def main():
    from pyproj import Transformer
    tr, w, h = grid()
    m = commune_mask()
    r = {k: read_tif(INTERIM / f"{f}.tif").astype(np.float64) for k, f in [
        ("LST", "lst_mean"), ("NDVI", "ndvi_mean"), ("NDBI", "ndbi_mean"), ("ALBEDO", "albedo_mean"),
        ("ELEV", "elev"), ("SLOPE", "slope"), ("SVF", "svf"), ("HW", "hw"),
        ("POPDENS", "popdens"), ("SOCVULN", "socvuln"), ("NOBS", "n_obs")]}
    ratio = np.clip((r["NDVI"] - NDVI_SOIL) / (NDVI_VEG - NDVI_SOIL), 0, 1)
    r["ISA"] = 1.0 - ratio ** 2

    (lon, lat), cname, cid = casbah_point()
    cx, cy = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True).transform(lon, lat)
    cols, rows = np.meshgrid(np.arange(w), np.arange(h))
    X = tr.c + (cols + 0.5) * RES
    Y = tr.f - (rows + 0.5) * RES
    r["DIST"] = np.hypot(X - cx, Y - cy)

    keys = ["LST", "NDVI", "NDBI", "ALBEDO", "ISA", "ELEV", "SLOPE", "SVF", "HW", "DIST", "POPDENS", "SOCVULN"]
    ok = m & (r["NOBS"] >= MIN_OBS) & np.all([np.isfinite(r[k]) for k in keys], axis=0)
    df = pd.DataFrame({"x": X[ok], "y": Y[ok], **{k: r[k][ok] for k in keys}, "NOBS": r["NOBS"][ok].astype(int)})
    df = df.round({"x": 1, "y": 1, "LST": 3, "NDVI": 4, "NDBI": 4, "ALBEDO": 4, "ISA": 4, "ELEV": 1, "SLOPE": 2,
                   "SVF": 4, "HW": 4, "DIST": 1, "POPDENS": 1, "SOCVULN": 4})
    df.to_csv(DATA / "grid.csv", index=False)

    rng = np.random.default_rng(SEED)
    q = pd.qcut(df["NDVI"].rank(method="first"), 5, labels=False)
    idx = np.concatenate([rng.choice(np.flatnonzero(q.to_numpy() == k), N_SAMPLE // 5, replace=False) for k in range(5)])
    sample = df.iloc[np.sort(idx)].drop(columns=["POPDENS", "SOCVULN"])
    sample.to_csv(DATA / "sample.csv", index=False)

    scenes = pd.read_csv(INTERIM / "landsat_scenes.csv")
    kept = scenes[scenes["kept"] == True]                                # noqa: E712
    g = load_json(INTERIM / "grid.json")
    bs = load_json(INTERIM / "buildings_summary.json")
    elev_c = r["ELEV"][m]
    import rasterio, pyproj, shapely, scipy, sklearn
    info = {
        "osm_date": OSM_DATE, "commune_osm_id": g["commune_id"], "commune_area_km2": g["commune_area_km2"],
        "commune_pixels": int(m.sum()), "grid_pixels": int(len(df)),
        "excluded_pixels": int(m.sum() - len(df)),
        "acquisitions_candidate": int(len(scenes)), "acquisitions_kept": int(len(kept)),
        "scenes_kept": int(kept["ids"].str.split().str.len().sum()),
        "first_date": str(kept["date"].min()), "last_date": str(kept["date"].max()),
        "landsat8_kept": int((kept["platform"] == "landsat-8").sum()),
        "landsat9_kept": int((kept["platform"] == "landsat-9").sum()),
        "nobs_min": int(df["NOBS"].min()), "nobs_median": int(df["NOBS"].median()), "nobs_max": int(df["NOBS"].max()),
        "elev_min": float(np.nanmin(elev_c)), "elev_max": float(np.nanmax(elev_c)),
        "elev_p05": float(np.nanpercentile(elev_c, 5)), "elev_p95": float(np.nanpercentile(elev_c, 95)),
        "casbah": {"lon": lon, "lat": lat, "name": cname, "osm_id": cid},
        "buildings": bs, "n_sample": int(len(sample)),
        "versions": {"python": platform.python_version(), "rasterio": rasterio.__version__,
                     "gdal": rasterio.__gdal_version__, "pyproj": pyproj.__version__, "shapely": shapely.__version__,
                     "numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
    }
    save_json(info, DATA / "pipeline_summary.json")

    def r10(v, up=False):
        return int(np.ceil(v / 10) * 10) if up else int(np.floor(v / 10) * 10)
    words = {5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}

    def pct1(v):
        """Percentage with one decimal; values that would print as 0.0 are written as 'less than 0.1'."""
        return "less than 0.1" if 0 < v < 0.05 else f"{v:.1f}"

    def count_or_no(n):
        return "no" if n == 0 else f"{n:,}".replace(",", "{,}")

    nb = max(bs["buildings_in_commune"], 1)
    hp = {k: 100.0 * v / nb for k, v in bs["by_height_method"].items()}      # exact shares from the counts
    mac = {
        "areaKm": f"{g['commune_area_km2']:.2f}",
        "elevMin": f"{r10(info['elev_min'])}", "elevMax": f"{r10(info['elev_max'], up=True):,}".replace(",", "{,}"),
        "nScenes": str(info["acquisitions_kept"]), "nScenesCand": str(info["acquisitions_candidate"]),
        "nObsMin": str(info["nobs_min"]), "nObsMedian": str(info["nobs_median"]), "nObsMax": str(info["nobs_max"]),
        "pctDefaultHeight": pct1(hp.get("default 6 m", 0)), "pctHeightTag": pct1(hp.get("height tag", 0)),
        "pctLevels": pct1(hp.get("levels x 3 m", 0)), "nBuildings": f"{bs['buildings_in_commune']:,}".replace(",", "{,}"),
        "pctOsmHeight": pct1(hp.get("height tag", 0) + hp.get("levels x 3 m", 0)), "pctGhsl": pct1(hp.get("GHSL 100 m", 0)),
        "pctOpenBuildings": f"{bs['pct_openbuildings']:.0f}",
        "footprintKm": f"{bs['footprint_area_km2']:.1f}", "medianHeight": f"{bs['median_height_m']:.1f}",
        "nGridPixels": f"{len(df):,}".replace(",", "{,}"), "nExcluded": count_or_no(info["excluded_pixels"]),
        "osmDate": "1 December 2026",
        "rioVersion": rasterio.__version__, "gdalVersion": rasterio.__gdal_version__,
        "pyprojVersion": pyproj.__version__, "shapelyVersion": shapely.__version__,
        "scipyVersion": scipy.__version__, "numpyVersion": np.__version__,
    }
    # acquisitions that could not be read (bands refused by the archive even after retries)
    unread = scenes[scenes["error"].notna()] if "error" in scenes else scenes.iloc[0:0]
    info["acquisitions_unreadable"] = [f"{d} path {p}" for d, p in zip(unread["date"], unread["path"])]
    save_json(info, DATA / "pipeline_summary.json")
    if len(unread):
        dates = ", ".join(pd.to_datetime(d).strftime("%-d %B %Y").lstrip("0") if platform.system() != "Windows"
                          else pd.to_datetime(d).strftime("%#d %B %Y") for d in unread["date"])
        mac["scenesUnreadable"] = (f"; one acquisition ({dates}) could not be used because some of its bands could "
                                   f"not be downloaded from the archive" if len(unread) == 1 else
                                   f"; {words.get(len(unread), len(unread))} acquisitions ({dates}) could not be used "
                                   f"because some of their bands could not be downloaded from the archive")
    else:
        mac["scenesUnreadable"] = ""
    gen = ROOT / "paper" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by analysis/pipeline/p06_tables.py from data/pipeline_summary.json. Do not edit."]
    lines += [f"\\renewcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()]
    (gen / "numbers_pipeline.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k not in ("versions",)}, indent=1))
    print(f"grid.csv {len(df)} rows; sample.csv {len(sample)} rows")


if __name__ == "__main__":
    main()

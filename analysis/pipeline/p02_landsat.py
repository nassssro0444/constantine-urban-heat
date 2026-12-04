"""Step 2. Mean summer LST and spectral indices from Landsat 8/9 Collection 2 Level 2.

Source: Microsoft Planetary Computer STAC (collection landsat-c2-l2), Tier 1 scenes of June-August 2015-2025.
Scenes of the same date and path (rows 034 and 035) form one acquisition. Each band is read on the 30 m
study grid (UTM 32N) with nearest-neighbour resampling. Pixels flagged in QA_PIXEL as fill, dilated cloud,
cloud, cloud shadow or snow (bits 0, 1, 3, 4, 5) are masked. An acquisition is kept when at least 90% of the
commune is clear (less than 10% cloud cover over the study area). For each pixel, LST and the indices are
averaged over all clear observations.

Writes data/interim/lst_mean.tif, ndvi_mean.tif, ndbi_mean.tif, albedo_mean.tif, n_obs.tif, landsat_scenes.csv
"""
from __future__ import annotations

import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from pyproj import Transformer

from common import CRS, INTERIM, commune_mask, grid, write_tif

os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif,.TIF")
os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "5")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")

YEARS = range(2015, 2026)
MIN_CLEAR = 0.90
BAD_BITS = (1 << 0) | (1 << 1) | (1 << 3) | (1 << 4) | (1 << 5)
BANDS = ["blue", "red", "nir08", "swir16", "swir22", "lwir11"]

TR, W, H = grid()
MASK = commune_mask()
NPIX = int(MASK.sum())


def read_on_grid(href: str) -> np.ndarray:
    with rasterio.open(planetary_computer.sign(href)) as src:
        with WarpedVRT(src, crs=CRS, transform=TR, width=W, height=H, resampling=Resampling.nearest,
                       nodata=0) as vrt:
            return vrt.read(1)


def mosaic(items, asset):
    out = None
    for it in items:
        a = read_on_grid(it.assets[asset].href)
        out = a if out is None else np.where(out == 0, a, out)
    return out


def process(key, items):
    qa = mosaic(items, "qa_pixel").astype(np.uint32)
    clear = (qa != 0) & ((qa & BAD_BITS) == 0)
    frac = float((clear & MASK).sum()) / NPIX
    rec = {"date": key[0], "path": key[1], "ids": " ".join(i.id for i in items),
           "platform": items[0].properties.get("platform"),
           "scene_cloud_cover": float(np.mean([i.properties["eo:cloud_cover"] for i in items])),
           "clear_fraction_commune": round(frac, 4), "kept": frac >= MIN_CLEAR}
    if not rec["kept"]:
        return rec, None
    dn = {b: mosaic(items, b).astype(np.float64) for b in BANDS}
    ok = clear & np.all([dn[b] > 0 for b in BANDS], axis=0)
    sr = {b: dn[b] * 2.75e-5 - 0.2 for b in BANDS[:-1]}
    lst = dn["lwir11"] * 0.00341802 + 149.0 - 273.15
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (sr["nir08"] - sr["red"]) / (sr["nir08"] + sr["red"])
        ndbi = (sr["swir16"] - sr["nir08"]) / (sr["swir16"] + sr["nir08"])
    alb = (0.356 * sr["blue"] + 0.130 * sr["red"] + 0.373 * sr["nir08"] + 0.085 * sr["swir16"]
           + 0.072 * sr["swir22"] - 0.0018)
    ok &= np.isfinite(ndvi) & np.isfinite(ndbi) & (np.abs(ndvi) <= 1) & (np.abs(ndbi) <= 1)
    return rec, {"ok": ok, "lst": lst, "ndvi": ndvi, "ndbi": ndbi, "albedo": alb}


def process_retry(key, items, tries=4):
    """Network reads fail now and then; try again (fresh signature each time) before recording a failure."""
    for t in range(tries):
        try:
            return process(key, items)
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(20 * (t + 1))


def main():
    t0 = time.time()
    to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform
    x0, y1 = TR.c, TR.f
    x1, y0 = x0 + W * TR.a, y1 + H * TR.e
    lon0, lat0 = to_ll(x0, y0)
    lon1, lat1 = to_ll(x1, y1)
    bbox = [min(lon0, lon1), min(lat0, lat1), max(lon0, lon1), max(lat0, lat1)]
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    items = []
    for y in YEARS:
        s = cat.search(collections=["landsat-c2-l2"], bbox=bbox, datetime=f"{y}-06-01/{y}-08-31",
                       query={"platform": {"in": ["landsat-8", "landsat-9"]},
                              "landsat:collection_category": {"eq": "T1"}})
        items += list(s.items())
    groups = defaultdict(list)
    for it in items:
        groups[(it.datetime.strftime("%Y-%m-%d"), it.properties["landsat:wrs_path"])].append(it)
    print(f"{len(items)} Tier 1 scenes, {len(groups)} acquisitions (date x path); bbox {np.round(bbox, 3).tolist()}")

    acc = {k: np.zeros((H, W)) for k in ("lst", "ndvi", "ndbi", "albedo")}
    n = np.zeros((H, W), dtype=np.int32)
    records = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(process_retry, k, v): k for k, v in groups.items()}
        for i, f in enumerate(as_completed(futs), 1):
            k = futs[f]
            try:
                rec, arrs = f.result()
            except Exception as e:                       # keep going; the failure is recorded
                rec, arrs = {"date": k[0], "path": k[1], "ids": "", "kept": False, "error": repr(e)[:200]}, None
            records.append(rec)
            if arrs is not None:
                ok = arrs["ok"]
                for key in acc:
                    acc[key][ok] += arrs[key][ok]
                n[ok] += 1
            if i % 10 == 0:
                print(f"  {i}/{len(groups)} acquisitions, {sum(r.get('kept', False) for r in records)} kept, "
                      f"{time.time() - t0:.0f} s")
    df = pd.DataFrame(records).sort_values(["date", "path"])
    df.to_csv(INTERIM / "landsat_scenes.csv", index=False)
    if "error" in df and df["error"].notna().any():
        print("READ ERRORS:", df[df["error"].notna()][["date", "path", "error"]].to_string())
    with np.errstate(invalid="ignore", divide="ignore"):
        for key, arr in acc.items():
            mean = np.where(n > 0, arr / np.maximum(n, 1), np.nan)
            write_tif(INTERIM / f"{key}_mean.tif", mean, TR)
    write_tif(INTERIM / "n_obs.tif", n, TR, nodata=-1, dtype="int32")
    kept = df[df["kept"]]
    print(f"kept {len(kept)} of {len(df)} acquisitions ({kept['ids'].str.split().str.len().sum()} scenes); "
          f"clear observations per commune pixel: min {n[MASK].min()}, median {int(np.median(n[MASK]))}, "
          f"max {n[MASK].max()}; {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

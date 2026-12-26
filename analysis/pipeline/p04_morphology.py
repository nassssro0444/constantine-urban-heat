"""Step 4. Building heights, sky view factor (SVF) and height-to-width ratio (H/W).

Footprints and heights come from p04a_buildings.py (OpenStreetMap and Google Open Buildings; heights from the
OpenStreetMap tags, else GHSL, else 6 m). Footprints are rasterized at 5 m and added to the 5 m terrain (NASADEM)
to form a surface model.

SVF: horizon elevation angles in 16 azimuth directions (every 22.5 deg) within 100 m, from every 5 m cell;
SVF = 1 - mean(sin(horizon angle)) (Zaksek et al. 2011), i.e. the visible fraction of the sky hemisphere.
The 30 m value is the mean over the ground cells (outside building footprints) of the pixel; a pixel entirely
covered by buildings takes the mean over all its cells.

H/W in a 90 x 90 m moving window (3 x 3 pixels): H = mean building height (area-weighted over footprint cells);
W = mean street width, estimated on the street centre lines (OpenStreetMap, bridges and tunnels excluded) as twice
the distance to the nearest building footprint, capped at 100 m. Windows without a street use the same estimate
over all ground cells. Windows without buildings have H/W = 0.

Writes data/interim/svf.tif, hw.tif, bld_frac.tif and buildings_summary.json, and the parts of H/W: bld_height.tif (H, m),
street_width.tif (W, m) and street_cells.tif (number of 5 m street cells in the window; 0: W comes from the ground cells).
"""
from __future__ import annotations

import json

import numpy as np
import shapely
from pyproj import Transformer
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt, uniform_filter
from shapely.ops import transform as shp_transform

from common import CRS, FINE, INTERIM, RES, commune_mask, fine_grid, grid, read_tif, save_json, write_tif

N_DIR, RADIUS, W_CAP = 16, 100.0, 100.0
K = int(RES / FINE)                                       # 6 fine cells per 30 m pixel


def load(name):
    return json.loads((INTERIM / f"osm_{name}.geojson").read_text(encoding="utf-8"))["features"]


def block_mean(a, valid):
    """Mean of a over valid cells in each K x K block -> (sum, count) at 30 m."""
    h, w = a.shape[0] // K, a.shape[1] // K
    s = np.where(valid, a, 0.0).reshape(h, K, w, K).sum(axis=(1, 3))
    c = valid.reshape(h, K, w, K).sum(axis=(1, 3))
    return s, c


def horizon_svf(dsm):
    h, w = dsm.shape
    acc = np.zeros_like(dsm, dtype=np.float32)
    for k in range(N_DIR):
        phi = np.radians(k * 360.0 / N_DIR)
        best = np.zeros_like(dsm, dtype=np.float32)
        seen = set()
        for s in range(1, int(RADIUS / FINE) + 1):
            dx = int(round(s * np.sin(phi)))
            dy = int(round(-s * np.cos(phi)))
            if (dx, dy) in seen or (dx == 0 and dy == 0):
                continue
            seen.add((dx, dy))
            dist = FINE * np.hypot(dx, dy)
            if dist > RADIUS + 1e-6:
                continue
            shifted = np.full_like(dsm, -np.inf)
            ys, yd = (slice(dy, h), slice(0, h - dy)) if dy >= 0 else (slice(0, h + dy), slice(-dy, h))
            xs, xd = (slice(dx, w), slice(0, w - dx)) if dx >= 0 else (slice(0, w + dx), slice(-dx, w))
            shifted[yd, xd] = dsm[ys, xs]
            ang = np.arctan((shifted - dsm) / dist)
            np.maximum(best, ang, out=best, where=np.isfinite(ang))
        acc += np.sin(np.clip(best, 0, None))
    return 1.0 - acc / N_DIR


def main():
    tr, w, h = grid()
    ftr, fw, fh = fine_grid()
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform
    commune = shapely.geometry.shape(json.loads((INTERIM / "commune_utm.geojson").read_text(encoding="utf-8"))
                                     ["features"][0]["geometry"])

    blds = []
    for f in json.loads((INTERIM / "buildings_utm.geojson").read_text(encoding="utf-8"))["features"]:
        p = f["properties"]
        blds.append((shapely.geometry.shape(f["geometry"]), p["height"], p["how"], p["source"]))
    blds.sort(key=lambda b: b[1])                         # taller footprints written last
    in_commune = [b for b in blds if commune.contains(b[0].representative_point())]
    hows, srcs = {}, {}
    for b in in_commune:
        hows[b[2]] = hows.get(b[2], 0) + 1
        srcs[b[3]] = srcs.get(b[3], 0) + 1
    n_b = len(in_commune)
    pct = lambda k: round(100.0 * hows.get(k, 0) / max(n_b, 1), 1)
    summary = {"buildings_in_commune": n_b, "by_height_method": hows, "by_source": srcs,
               "pct_default_height": pct("default 6 m"), "pct_height_tag": pct("height tag"),
               "pct_levels": pct("levels x 3 m"), "pct_ghsl": pct("GHSL 100 m"),
               "pct_openbuildings": round(100.0 * srcs.get("Open Buildings", 0) / max(n_b, 1), 1),
               "footprint_area_km2": round(sum(b[0].area for b in in_commune) / 1e6, 3),
               "median_height_m": float(np.median([b[1] for b in in_commune])) if n_b else None}
    print("buildings in the commune:", summary)

    bh = rasterize([(b[0], b[1]) for b in blds], out_shape=(fh, fw), transform=ftr, fill=0.0, dtype="float32")
    bmask = bh > 0
    dem5 = read_tif(INTERIM / "dem_5m.tif").astype(np.float32)
    dsm = np.where(np.isnan(dem5), np.nanmean(dem5), dem5) + bh

    svf5 = horizon_svf(dsm)
    s_g, c_g = block_mean(svf5, ~bmask)
    s_a, c_a = block_mean(svf5, np.ones_like(bmask))
    svf = np.where(c_g > 0, s_g / np.maximum(c_g, 1), s_a / c_a).astype(np.float32)

    streets = []
    for f in load("streets"):
        p = f["properties"]
        if p.get("bridge") in ("yes", "viaduct") or p.get("tunnel") in ("yes", "building_passage"):
            continue
        streets.append(shp_transform(to_utm, shapely.geometry.shape(f["geometry"])))
    smask = rasterize([(g, 1) for g in streets], out_shape=(fh, fw), transform=ftr, fill=0, dtype="uint8",
                      all_touched=True).astype(bool) & ~bmask
    width = np.minimum(2.0 * FINE * distance_transform_edt(~bmask), W_CAP).astype(np.float32)

    sh, nh = block_mean(bh, bmask)
    sw, nw = block_mean(width, smask)
    sg, ng = block_mean(width, ~bmask)
    box = lambda a: uniform_filter(a.astype(np.float64), size=3, mode="constant") * 9.0
    SH, NH, SW, NW, SG, NG = map(box, (sh, nh, sw, nw, sg, ng))
    # the box filter works in floating point: counts that should be 0 can come out as 1e-15, which would
    # divide a near-zero sum by a near-zero count; counts are whole numbers of 5 m cells, so round them
    NH, NW, NG = np.rint(NH), np.rint(NW), np.rint(NG)
    with np.errstate(invalid="ignore", divide="ignore"):
        Hm = SH / NH
        Wm = np.where(NW >= 1, SW / NW, SG / NG)
        Wm = np.where(np.isfinite(Wm), Wm, 2 * FINE)       # window entirely covered by buildings
        hw = np.where(NH >= 1, Hm / np.maximum(Wm, FINE), 0.0).astype(np.float32)
    bfrac = (block_mean(bmask.astype(np.float32), np.ones_like(bmask))[0] / (K * K)).astype(np.float32)

    write_tif(INTERIM / "svf.tif", svf, tr)
    write_tif(INTERIM / "hw.tif", hw, tr)
    write_tif(INTERIM / "bld_frac.tif", bfrac, tr)
    write_tif(INTERIM / "bld_height.tif", np.where(NH >= 1, Hm, np.nan), tr)
    write_tif(INTERIM / "street_width.tif", Wm, tr)
    write_tif(INTERIM / "street_cells.tif", NW, tr)
    m = commune_mask()
    summary.update({"svf_commune_mean": float(np.nanmean(svf[m])), "hw_commune_p95": float(np.nanpercentile(hw[m], 95)),
                    "hw_commune_max": float(np.nanmax(hw[m])), "street_cells": int(smask.sum())})
    save_json(summary, INTERIM / "buildings_summary.json")
    print(f"SVF mean {summary['svf_commune_mean']:.3f}; H/W p95 {summary['hw_commune_p95']:.2f}, "
          f"max {summary['hw_commune_max']:.2f}")


if __name__ == "__main__":
    main()

"""Step 5. Population density, share aged 65 and over, income proxy and social vulnerability.

WorldPop 2020 constrained estimates adjusted to UN totals (100 m, people allocated to built-settlement cells;
Bondarenko et al. 2020):
counts are converted to inhabitants per km2 with the area of each geographic cell, then resampled to the 30 m grid
by nearest neighbour. The share aged 65 and over is the sum of the male and female 65-69, 70-74, 75-79 and 80+
rasters divided by the total count. The income proxy is the inverse density of commercial points of interest
(OpenStreetMap shops, offices and commercial amenities) within 500 m. The social vulnerability index is the
mean of the min-max normalized share aged 65+ and income proxy (weights 0.5 each), over the commune.

Writes data/interim/popdens.tif, share65.tif, poi_density.tif, income_proxy.tif, socvuln.tif
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from scipy.ndimage import convolve

from common import CRS, INTERIM, RAW, RES, commune_mask, grid, write_tif

BASE = "https://data.worldpop.org/GIS/"
# Both products are adjusted to the UN 2020 totals (WorldPop DOIs 10.5258/SOTON/WP00685 and WP00698).
FILES = {"ppp": "Population/Global_2000_2020_Constrained/2020/BSGM/DZA/dza_ppp_2020_UNadj_constrained.tif"}
for sex in ("m", "f"):
    for age in (65, 70, 75, 80):
        FILES[f"{sex}{age}"] = f"AgeSex_structures/Global_2000_2020_Constrained/2020/DZA/dza_{sex}_{age}_2020_constrained.tif"
POI_RADIUS = 500.0


def fetch(rel: str) -> Path:
    out = RAW / "worldpop" / Path(rel).name
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        with requests.get(BASE + rel, stream=True, timeout=120, headers={"User-Agent": "research-client/1.0"}) as r:
            r.raise_for_status()
            tmp = out.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.rename(out)
    return out


def to_grid(path: Path, tr, w, h, density: bool):
    to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform
    lon0, lat0 = to_ll(tr.c, tr.f + h * tr.e)
    lon1, lat1 = to_ll(tr.c + w * tr.a, tr.f)
    with rasterio.open(path) as src:
        win = from_bounds(min(lon0, lon1) - 0.01, min(lat0, lat1) - 0.01, max(lon0, lon1) + 0.01,
                          max(lat0, lat1) + 0.01, src.transform).round_offsets().round_lengths()
        a = src.read(1, window=win).astype(np.float64)
        a[(a == src.nodata) | ~np.isfinite(a) | (a < 0)] = 0.0       # constrained: no settlement -> 0 people
        wtr = src.window_transform(win)
    if density:
        rows = np.arange(a.shape[0])
        lat = wtr.f + (rows + 0.5) * wtr.e
        cell_km2 = (abs(wtr.e) * 111.32) * (wtr.a * 111.32 * np.cos(np.radians(lat)))
        a = a / cell_km2[:, None]
    out = np.zeros((h, w), dtype=np.float64)
    reproject(a, out, src_transform=wtr, src_crs="EPSG:4326", dst_transform=tr, dst_crs=CRS,
              resampling=Resampling.nearest)
    return out


def minmax(a, m):
    lo, hi = np.nanmin(a[m]), np.nanmax(a[m])
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def main():
    tr, w, h = grid()
    m = commune_mask()
    paths = {k: fetch(v) for k, v in FILES.items()}
    popd = to_grid(paths["ppp"], tr, w, h, density=True)
    ppp = to_grid(paths["ppp"], tr, w, h, density=False)
    old = sum(to_grid(paths[k], tr, w, h, density=False) for k in FILES if k != "ppp")
    with np.errstate(invalid="ignore", divide="ignore"):
        share65 = np.where(ppp > 0, old / ppp, np.nan)
    # pixels without residents: use the commune-wide share (they get no weight from density anyway)
    share65 = np.where(np.isfinite(share65), np.clip(share65, 0, 1), np.nanmean(share65[m]))

    pois = json.loads((INTERIM / "osm_pois.geojson").read_text(encoding="utf-8"))["features"]
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform
    cnt = np.zeros((h, w))
    for f in pois:
        x, y = to_utm(*f["geometry"]["coordinates"])
        c, r = int((x - tr.c) // RES), int((tr.f - y) // RES)
        if 0 <= r < h and 0 <= c < w:
            cnt[r, c] += 1
    rad = int(POI_RADIUS // RES)
    yy, xx = np.mgrid[-rad:rad + 1, -rad:rad + 1]
    disk = ((xx * RES) ** 2 + (yy * RES) ** 2 <= POI_RADIUS ** 2).astype(float)
    poi_dens = convolve(cnt, disk, mode="constant") / (disk.sum() * RES * RES / 1e6)   # POIs per km2
    income_proxy = 1.0 - minmax(np.log1p(poi_dens), m)
    socvuln = 0.5 * minmax(share65, m) + 0.5 * income_proxy

    for name, arr in [("popdens", popd), ("share65", share65), ("poi_density", poi_dens),
                      ("income_proxy", income_proxy), ("socvuln", socvuln)]:
        write_tif(INTERIM / f"{name}.tif", arr, tr)
    print(f"population (approx., from density x area): {float((popd[m] * RES * RES / 1e6).sum()):,.0f}; "
          f"share 65+ in the commune {np.nansum(old[m]) / max(np.nansum(ppp[m]), 1):.3f}; "
          f"{len(pois)} POIs; POI density max {poi_dens[m].max():.0f}/km2")


if __name__ == "__main__":
    main()

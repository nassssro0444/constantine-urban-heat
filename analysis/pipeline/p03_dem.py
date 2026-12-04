"""Step 3. Elevation and slope from NASADEM (the reprocessed SRTM, 1 arc-second), Planetary Computer.

Writes data/interim/elev.tif and slope.tif (30 m, bilinear) and dem_5m.tif (5 m, bilinear; terrain for the SVF).
"""
from __future__ import annotations

import numpy as np
import planetary_computer
import pystac_client
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from pyproj import Transformer

from common import CRS, INTERIM, RES, fine_grid, grid, write_tif


def warp(hrefs, tr, w, h):
    out = np.full((h, w), np.nan, dtype=np.float32)
    for href in hrefs:
        with rasterio.open(planetary_computer.sign(href)) as src:
            with WarpedVRT(src, crs=CRS, transform=tr, width=w, height=h, resampling=Resampling.bilinear,
                           src_nodata=src.nodata, nodata=np.nan, dtype="float32") as vrt:
                a = vrt.read(1)
        out = np.where(np.isnan(out), a, out)
    return out


def main():
    tr, w, h = grid()
    to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform
    lon0, lat0 = to_ll(tr.c, tr.f + h * tr.e)
    lon1, lat1 = to_ll(tr.c + w * tr.a, tr.f)
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    items = list(cat.search(collections=["nasadem"], bbox=[lon0, lat0, lon1, lat1]).items())
    hrefs = [it.assets["elevation"].href for it in items]
    print("NASADEM tiles:", [it.id for it in items])

    elev = warp(hrefs, tr, w, h)
    gy, gx = np.gradient(elev.astype(np.float64), RES)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    write_tif(INTERIM / "elev.tif", elev, tr)
    write_tif(INTERIM / "slope.tif", slope, tr)

    ftr, fw, fh = fine_grid()
    dem5 = warp(hrefs, ftr, fw, fh)
    write_tif(INTERIM / "dem_5m.tif", dem5, ftr)
    print(f"elevation {np.nanmin(elev):.0f}-{np.nanmax(elev):.0f} m on the grid; 5 m terrain {fw} x {fh}")


if __name__ == "__main__":
    main()

"""Step 3b. Terrain for the relief map (Figure 1a) over the whole map frame: the commune plus the summit of
Djebel El Ouahch, which lies just outside it, with a 2 km margin. NASADEM, 30 m, bilinear (as in p03_dem.py).
Used only for the figure.

Writes data/interim/relief_frame.tif
"""
from __future__ import annotations

import json

import numpy as np
import pystac_client
import shapely
from pyproj import Transformer
from rasterio.transform import from_origin

from common import CRS, INTERIM, RES, write_tif
from p03_dem import warp

MARGIN = 2000.0


def main():
    com = shapely.geometry.shape(json.loads((INTERIM / "commune_utm.geojson").read_text(encoding="utf-8"))
                                 ["features"][0]["geometry"])
    feats = json.loads((INTERIM / "osm_named.geojson").read_text(encoding="utf-8"))["features"]
    lon, lat = [f for f in feats if f["properties"]["tags"].get("natural") == "peak"][0]["geometry"]["coordinates"]
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform
    px, py = to_utm(lon, lat)
    b = com.bounds
    x0 = np.floor((min(b[0], px) - MARGIN) / RES) * RES
    x1 = np.ceil((max(b[2], px) + MARGIN) / RES) * RES
    y0 = np.floor((min(b[1], py) - MARGIN) / RES) * RES
    y1 = np.ceil((max(b[3], py) + MARGIN) / RES) * RES
    w, h = int((x1 - x0) / RES), int((y1 - y0) / RES)
    tr = from_origin(x0, y1, RES, RES)
    to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform
    lo0, la0 = to_ll(x0, y0)
    lo1, la1 = to_ll(x1, y1)
    cat = pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1")
    items = list(cat.search(collections=["nasadem"], bbox=[min(lo0, lo1), min(la0, la1),
                                                         max(lo0, lo1), max(la0, la1)]).items())
    relief = warp([it.assets["elevation"].href for it in items], tr, w, h)
    write_tif(INTERIM / "relief_frame.tif", relief, tr)
    print(f"relief frame {w} x {h} px, tiles {[it.id for it in items]}, elevation {np.nanmin(relief):.0f}-"
          f"{np.nanmax(relief):.0f} m")


if __name__ == "__main__":
    main()

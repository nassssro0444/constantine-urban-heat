"""Shared settings for the data pipeline (study grid, paths, raster helpers).

The pipeline rebuilds every input of the analysis from public data:
  p01_osm.py        OpenStreetMap (Geofabrik extract): commune boundary, buildings, streets, rivers, POIs
  p02_landsat.py    Landsat 8/9 Collection 2 Level 2 (Microsoft Planetary Computer): summer LST and indices
  p03_dem.py        NASADEM: elevation, slope, 5 m terrain for the sky view factor
  p04_morphology.py building heights, sky view factor (SVF), height-to-width ratio (H/W)
  p05_population.py WorldPop 2020: population density, share aged 65+, income proxy, social vulnerability
  p06_tables.py     grid.csv and sample.csv for analysis/revision_analyses.py, plus pipeline macros
  p07_maps.py       Figures 1 and 2
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=DeprecationWarning)   # shapely.ops.transform (still correct)

ROOT = Path(__file__).resolve().parents[2]          # constantine_paper/
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
for d in (RAW, INTERIM):
    d.mkdir(parents=True, exist_ok=True)

OSM_PBF = RAW / "osm" / "algeria-261201.osm.pbf"     # Geofabrik extract of 1 December 2026
OSM_DATE = "2026-12-01"
EXTRACT_BBOX = (6.40, 36.15, 6.85, 36.55)            # lon/lat window read from the extract
CRS = "EPSG:32632"                                   # WGS 84 / UTM zone 32N
RES = 30.0                                           # analysis grid (Landsat)
FINE = 5.0                                           # morphology grid (SVF, H/W)
BUFFER_M = 300.0                                     # margin around the commune (SVF search radius 100 m)
SEED = 42

GRID_JSON = INTERIM / "grid.json"


def save_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def grid():
    """Return (transform, width, height) of the 30 m study grid (written by p01_osm.py)."""
    from rasterio.transform import Affine
    g = load_json(GRID_JSON)
    return Affine(RES, 0, g["xmin"], 0, -RES, g["ymax"]), g["width"], g["height"]


def fine_grid():
    from rasterio.transform import Affine
    g = load_json(GRID_JSON)
    k = int(RES / FINE)
    return Affine(FINE, 0, g["xmin"], 0, -FINE, g["ymax"]), g["width"] * k, g["height"] * k


def make_grid_from_bounds(xmin, ymin, xmax, ymax, origin=(15.0, 15.0)):
    """Snap a bounding box (UTM metres) to the Landsat 30 m pixel lattice (corners at 15 m modulo 30 m)."""
    ox, oy = origin
    x0 = math.floor((xmin - BUFFER_M - ox) / RES) * RES + ox
    x1 = math.ceil((xmax + BUFFER_M - ox) / RES) * RES + ox
    y0 = math.floor((ymin - BUFFER_M - oy) / RES) * RES + oy
    y1 = math.ceil((ymax + BUFFER_M - oy) / RES) * RES + oy
    return {"crs": CRS, "res": RES, "xmin": x0, "ymax": y1,
            "width": int(round((x1 - x0) / RES)), "height": int(round((y1 - y0) / RES))}


def write_tif(path: Path, arr: np.ndarray, transform, nodata=np.nan, dtype="float32"):
    import rasterio
    arr = np.asarray(arr)
    with rasterio.open(path, "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0], count=1,
                       dtype=dtype, crs=CRS, transform=transform, nodata=nodata,
                       compress="deflate", tiled=True) as dst:
        dst.write(arr.astype(dtype), 1)


def read_tif(path: Path) -> np.ndarray:
    import rasterio
    with rasterio.open(path) as src:
        return src.read(1)


def commune_mask() -> np.ndarray:
    """Boolean 30 m mask of the commune (pixel centre inside the boundary)."""
    return read_tif(INTERIM / "commune_mask.tif").astype(bool)

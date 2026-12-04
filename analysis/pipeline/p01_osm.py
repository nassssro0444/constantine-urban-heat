"""Step 1. OpenStreetMap layers from the Geofabrik extract of Algeria (1 December 2026).

Writes to data/interim/:
  osm_admin.geojson      administrative areas named Constantine (commune, daira, wilaya)
  osm_buildings.geojson  building footprints with height (m) and how it was obtained
  osm_streets.geojson    street centre lines (vehicular and pedestrian)
  osm_rivers.geojson     rivers and streams
  osm_pois.geojson       commercial points of interest (shops, offices, commercial amenities)
  osm_named.geojson      named places used for the maps and the distance to the centre
  grid.json, commune_mask.tif   the 30 m study grid (UTM 32N) and the commune mask
"""
from __future__ import annotations

import re
import time

import numpy as np
import osmium
import shapely
from shapely import wkb
from shapely.ops import transform as shp_transform
from pyproj import Transformer

from common import (EXTRACT_BBOX, GRID_JSON, INTERIM, OSM_PBF, make_grid_from_bounds, save_json,
                    write_tif, CRS, RES)

LON0, LAT0, LON1, LAT1 = EXTRACT_BBOX
STREET_TYPES = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
                "living_street", "service", "pedestrian", "footway", "steps", "motorway_link", "trunk_link",
                "primary_link", "secondary_link", "tertiary_link", "road"}
COMMERCIAL_AMENITY = {"restaurant", "cafe", "fast_food", "bank", "pharmacy", "marketplace", "bar", "ice_cream",
                      "bureau_de_change", "food_court", "pub", "atm", "clinic", "dentist", "doctors"}
NAME_PAT = re.compile(r"casbah|kasbah|qasbah|souika|m[ée]dina|vieille ville|ouahch|wahch|القصبة|السويقة|الوحش|rhumel|rummel|boumerzoug|sidi m.?cid",
                      re.I)


def num(s):
    if not s:
        return None
    m = re.match(r"\s*([0-9]+(?:[.,][0-9]+)?)", s)
    if not m:
        return None
    v = float(m.group(1).replace(",", "."))
    if "ft" in s or "'" in s:
        v *= 0.3048
    return v


def inside(lon, lat):
    return LON0 <= lon <= LON1 and LAT0 <= lat <= LAT1


class Collector(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.wkb = osmium.geom.WKBFactory()
        self.buildings, self.streets, self.rivers, self.pois, self.admin, self.named = [], [], [], [], [], []

    # ---- nodes: commercial POIs and named points
    def node(self, n):
        if not n.tags or not inside(n.location.lon, n.location.lat):
            return
        t = n.tags
        geom = {"type": "Point", "coordinates": [n.location.lon, n.location.lat]}
        if "shop" in t or "office" in t or t.get("amenity") in COMMERCIAL_AMENITY:
            self.pois.append({"type": "Feature", "geometry": geom,
                              "properties": {"id": f"n{n.id}", "kind": t.get("shop") or t.get("office") or t.get("amenity")}})
        name = " ".join(v for k, v in t if k.startswith("name"))
        if name and NAME_PAT.search(name):
            self.named.append({"type": "Feature", "geometry": geom,
                               "properties": {"id": f"n{n.id}", "name": t.get("name", ""), "name_fr": t.get("name:fr", ""),
                                              "tags": dict(t)}})

    # ---- ways: streets and rivers (lines)
    def way(self, w):
        t = w.tags
        hw, ww = t.get("highway"), t.get("waterway")
        if hw not in STREET_TYPES and ww not in ("river", "stream", "canal"):
            return
        try:
            first = w.nodes[0].location
            if not inside(first.lon, first.lat):
                return
            g = wkb.loads(self.wkb.create_linestring(w), hex=True)
        except Exception:
            return
        feat = {"type": "Feature", "geometry": shapely.geometry.mapping(g),
                "properties": {"id": f"w{w.id}", "highway": hw, "waterway": ww, "name": t.get("name", ""),
                               "width": num(t.get("width")), "bridge": t.get("bridge", ""), "tunnel": t.get("tunnel", "")}}
        (self.streets if hw in STREET_TYPES else self.rivers).append(feat)

    # ---- areas: buildings, admin boundaries, named areas, POI areas
    def area(self, a):
        t = a.tags
        is_bld = "building" in t and t.get("building") != "no"
        is_admin = t.get("boundary") == "administrative"
        name = " ".join(v for k, v in t if k.startswith("name"))
        is_named = bool(name and NAME_PAT.search(name))
        is_poi = "shop" in t or "office" in t or t.get("amenity") in COMMERCIAL_AMENITY
        if not (is_bld or is_admin or is_named or is_poi):
            return
        try:
            ring = next(iter(a.outer_rings()))
            loc = ring[0].location
            if is_admin:
                if not ("constantine" in name.lower() or "قسنطينة" in name):
                    return
            elif not inside(loc.lon, loc.lat):
                return
            g = wkb.loads(self.wkb.create_multipolygon(a), hex=True)
        except Exception:
            return
        oid = ("w" if a.from_way() else "r") + str(a.orig_id())
        if is_admin:
            self.admin.append({"type": "Feature", "geometry": shapely.geometry.mapping(g),
                               "properties": {"id": oid, "name": t.get("name", ""), "name_fr": t.get("name:fr", ""),
                                              "admin_level": t.get("admin_level", "")}})
            return
        if is_bld:
            h, lv = num(t.get("height")), num(t.get("building:levels"))
            if h is not None and 2.0 <= h <= 300.0:
                height, how = h, "height tag"
            elif lv is not None and 1.0 <= lv <= 60.0:
                height, how = 3.0 * lv, "levels x 3 m"
            else:
                height, how = 6.0, "default 6 m"
            self.buildings.append({"type": "Feature", "geometry": shapely.geometry.mapping(g),
                                   "properties": {"id": oid, "building": t.get("building"), "height": height, "how": how}})
        if is_named:
            self.named.append({"type": "Feature", "geometry": shapely.geometry.mapping(g),
                               "properties": {"id": oid, "name": t.get("name", ""), "name_fr": t.get("name:fr", ""),
                                              "tags": dict(t)}})
        if is_poi and not is_bld:
            c = g.representative_point()
            self.pois.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [c.x, c.y]},
                              "properties": {"id": oid, "kind": t.get("shop") or t.get("office") or t.get("amenity")}})


def fc(features):
    return {"type": "FeatureCollection", "features": features}


def parse():
    t0 = time.time()
    h = Collector()
    h.apply_file(str(OSM_PBF), locations=True, idx="flex_mem")
    print(f"parsed in {time.time() - t0:.0f} s: {len(h.buildings)} buildings, {len(h.streets)} streets, "
          f"{len(h.rivers)} waterways, {len(h.pois)} POIs, {len(h.admin)} admin areas, {len(h.named)} named")
    for name, feats in [("buildings", h.buildings), ("streets", h.streets), ("rivers", h.rivers),
                        ("pois", h.pois), ("admin", h.admin), ("named", h.named)]:
        save_json(fc(feats), INTERIM / f"osm_{name}.geojson")
    hows = {}
    for b in h.buildings:
        hows[b["properties"]["how"]] = hows.get(b["properties"]["how"], 0) + 1
    print("building heights (whole extract window):", hows)


def main():
    import sys
    import json
    if "--force" in sys.argv or not (INTERIM / "osm_named.geojson").exists():
        parse()
    admin = json.loads((INTERIM / "osm_admin.geojson").read_text(encoding="utf-8"))["features"]

    # ---- the commune: admin_level 8 area named Constantine that lies in the extract window
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform
    cands = []
    for f in admin:
        gll = shapely.geometry.shape(f["geometry"])
        p = gll.representative_point()
        g = shp_transform(to_utm, gll)
        cands.append((f["properties"]["admin_level"], f["properties"]["name"], f["properties"]["name_fr"],
                      g.area / 1e6, f["properties"]["id"], g, inside(p.x, p.y)))
    for c in sorted(cands, key=lambda c: c[3]):
        print(f"  admin_level={c[0]!s:>3} {c[2] or c[1]}: {c[3]:.2f} km2 ({c[4]}), in window: {c[6]}")
    commune = [c for c in cands if c[0] == "8" and c[6]]
    if len(commune) != 1:
        raise SystemExit("could not identify a single commune (admin_level 8) named Constantine; check the list above")
    lvl, nm, nm_fr, area_km2, oid, geom, _ = commune[0]
    g = make_grid_from_bounds(*geom.bounds)
    g.update({"commune_id": oid, "commune_name": nm, "commune_area_km2": round(area_km2, 2), "osm_date": "2026-12-01"})
    save_json(g, GRID_JSON)
    save_json(fc([{"type": "Feature", "geometry": shapely.geometry.mapping(geom),
                   "properties": {"id": oid, "name": nm, "area_km2": area_km2, "crs": CRS}}]),
              INTERIM / "commune_utm.geojson")

    from rasterio.features import rasterize
    from rasterio.transform import Affine
    tr = Affine(RES, 0, g["xmin"], 0, -RES, g["ymax"])
    mask = rasterize([(geom, 1)], out_shape=(g["height"], g["width"]), transform=tr, fill=0, dtype="uint8")
    write_tif(INTERIM / "commune_mask.tif", mask, tr, nodata=0, dtype="uint8")
    print(f"commune {nm_fr or nm} ({oid}): {area_km2:.2f} km2; grid {g['width']} x {g['height']} px; "
          f"{int(mask.sum())} pixels in the commune ({mask.sum() * RES * RES / 1e6:.2f} km2)")


if __name__ == "__main__":
    main()

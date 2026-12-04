"""Helper. Named places (suburbs, neighbourhoods, quarters, villages), industrial zones and the airport inside the
extract window, from the OpenStreetMap extract. Used only to describe where the HVI classes lie (Section 3.5).

Writes data/interim/osm_places.geojson
"""
from __future__ import annotations

import json

import osmium

from common import EXTRACT_BBOX, INTERIM, OSM_PBF

PLACE_TYPES = {"suburb", "neighbourhood", "quarter", "village", "hamlet", "town", "locality", "city_block"}


class Places(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.out = []

    def _keep(self, tags):
        return (tags.get("place") in PLACE_TYPES or tags.get("landuse") == "industrial" and "name" in tags
                or tags.get("aeroway") == "aerodrome")

    def _add(self, oid, lon, lat, tags):
        x0, y0, x1, y1 = EXTRACT_BBOX
        if x0 <= lon <= x1 and y0 <= lat <= y1 and "name" in tags:
            self.out.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                             "properties": {"id": oid, "name": tags.get("name"), "name_fr": tags.get("name:fr", ""),
                                            "kind": tags.get("place") or tags.get("landuse") or tags.get("aeroway")}})

    def node(self, n):
        if self._keep(n.tags):
            self._add(f"n{n.id}", n.location.lon, n.location.lat, n.tags)

    def area(self, a):
        if self._keep(a.tags):
            lons, lats = [], []
            for ring in a.outer_rings():
                for nd in ring:
                    lons.append(nd.lon)
                    lats.append(nd.lat)
            if lons:
                oid = f"{'w' if a.from_way() else 'r'}{a.orig_id()}"
                self._add(oid, sum(lons) / len(lons), sum(lats) / len(lats), a.tags)


def main():
    h = Places()
    h.apply_file(str(OSM_PBF), locations=True)
    (INTERIM / "osm_places.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": h.out},
                                                           ensure_ascii=False), encoding="utf-8")
    print(f"{len(h.out)} named places")


if __name__ == "__main__":
    main()

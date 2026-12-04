"""Step 8 (after analysis/revision_analyses.py). Descriptive numbers for Sections 2.1, 3.1 and 3.5.

Reads data/grid.csv, results/hvi_grid.csv, data/interim/share65.tif, osm_named.geojson (old city polygon) and
osm_places.geojson (p00_places.py). Writes results/places_hvi.csv (HVI classes within 300 m of each named place)
and paper/generated/numbers_places.tex.

Urban form classes (30 m pixels): dense = H/W > 0.5; built = 0 < H/W <= 0.5; vegetated = no building in the
90 m window and NDVI > 0.4; open = no building in the window and NDVI <= 0.4 (bare soil, fields, rock).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

from common import CRS, DATA, INTERIM, RES, ROOT, commune_mask, read_tif

CLASS = {1: "Very Low", 2: "Low", 3: "Moderate", 4: "High", 5: "Very High"}


def main():
    g = pd.read_csv(DATA / "grid.csv")
    h = pd.read_csv(ROOT / "results" / "hvi_grid.csv")
    d = h.merge(g, on=["x", "y"], how="inner", validate="one_to_one")
    assert len(d) == len(g) == len(h), "grid.csv and hvi_grid.csv do not cover the same pixels"
    km2 = (RES * RES) / 1e6

    hw0 = d["HW"] > 0
    form = np.select([d["HW"] > 0.5, hw0, d["NDVI"] > 0.4], ["dense", "built", "vegetated"], "open")
    lst_form = d.groupby(form)["LST"].mean()
    share_form = pd.Series(form).value_counts(normalize=True) * 100

    pop = d["POPDENS"].to_numpy()
    populated = pop > 0
    # share aged 65+ weighted by residents
    sh = read_tif(INTERIM / "share65.tif")
    m = commune_mask()
    popd_r = read_tif(INTERIM / "popdens.tif")
    w = np.where(m & np.isfinite(sh), popd_r, 0.0)
    share65 = float(np.nansum(sh * w) / np.nansum(w))

    # old city polygon (OpenStreetMap 'Vieille ville')
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform
    feats = json.loads((INTERIM / "osm_named.geojson").read_text(encoding="utf-8"))["features"]
    vv = [f for f in feats if "vieille ville" in (f["properties"].get("name", "") or "").lower()]
    poly = shapely.transform(shapely.geometry.shape(vv[0]["geometry"]),
                             lambda c: np.column_stack(to_utm(c[:, 0], c[:, 1])))
    inside = shapely.contains_xy(poly, d["x"].to_numpy(), d["y"].to_numpy())
    old = d[inside]

    vh = d["class"] == 5
    out = {
        "population": float(pop.sum() * km2), "share65_pct": 100 * share65,
        "populated_pct": 100 * populated.mean(), "popdens_max": float(pop.max()),
        "lst_form": lst_form.to_dict(), "share_form_pct": share_form.to_dict(),
        "lst_pop_weighted": float(np.average(d["LST"], weights=pop)), "lst_area_mean": float(d["LST"].mean()),
        "old_city": {"area_km2": poly.area / 1e6, "pixels": int(len(old)), "lst": float(old["LST"].mean()),
                     "popdens": float(old["POPDENS"].mean()), "hw": float(old["HW"].mean()),
                     "svf": float(old["SVF"].mean()), "ndvi": float(old["NDVI"].mean()),
                     "share_high_vh_pct": 100 * float((old["class"] >= 4).mean()),
                     "share_vh_pct": 100 * float((old["class"] == 5).mean())},
        "vh_unpopulated_pct": 100 * float((d.loc[vh, "POPDENS"] == 0).mean()),
        "r_lst_popdens_populated": float(np.corrcoef(d.loc[populated, "LST"], d.loc[populated, "POPDENS"])[0, 1]),
        "vl_mean_elev": float(d.loc[d["class"] == 1, "ELEV"].mean()),
        "vl_vegetated_pct": 100 * float((form[d["class"] == 1] == "vegetated").mean()),
    }

    # HVI classes around named places (300 m)
    tree = cKDTree(d[["x", "y"]].to_numpy())
    rows = []
    for f in json.loads((INTERIM / "osm_places.geojson").read_text(encoding="utf-8"))["features"]:
        x, y = to_utm(*f["geometry"]["coordinates"])
        idx = tree.query_ball_point([x, y], 300.0)
        if len(idx) < 20:
            continue
        s = d.iloc[idx]
        rows.append({"name": f["properties"]["name_fr"] or f["properties"]["name"], "kind": f["properties"]["kind"],
                     "osm_id": f["properties"]["id"], "pixels": len(idx), "lst": round(s["LST"].mean(), 1),
                     "popdens": round(s["POPDENS"].mean()), "hw": round(s["HW"].mean(), 2),
                     "share_high_vh": round(float((s["class"] >= 4).mean()), 2),
                     "modal_class": CLASS[int(s["class"].mode()[0])]})
    pl = pd.DataFrame(rows).sort_values("share_high_vh", ascending=False)
    pl.to_csv(ROOT / "results" / "places_hvi.csv", index=False)

    # ---- urban forms: one row per form plus the old city (Table: LST across urban forms)
    def summ(s):
        return {"share_pct": 100 * len(s) / len(d), "lst": float(s["LST"].mean()), "lst_sd": float(s["LST"].std()),
                "ndvi": float(s["NDVI"].mean()), "ndbi": float(s["NDBI"].mean()), "svf": float(s["SVF"].mean()),
                "hw": float(s["HW"].mean())}
    out["forms"] = {k: summ(d[form == k]) for k in ("dense", "built", "vegetated", "open")}
    out["forms"]["old_city"] = summ(old)

    # ---- robustness of the urban-form comparison to the two thresholds (H/W 0.3-0.7, NDVI 0.3-0.5)
    rob = []
    for hwt in (0.3, 0.5, 0.7):
        for nv in (0.3, 0.4, 0.5):
            f = np.select([d["HW"] > hwt, hw0, d["NDVI"] > nv], ["dense", "built", "vegetated"], "open")
            mm = d.groupby(f)["LST"].mean()
            rob.append({"hw": hwt, "ndvi": nv, **mm.to_dict(),
                        "open_hottest": bool(mm.idxmax() == "open"), "dense_below_built": bool(mm["dense"] < mm["built"])})
    rob = pd.DataFrame(rob)
    out["form_thresholds"] = rob.to_dict(orient="records")

    # ---- where the hottest and coolest tenths of the pixels lie (bearing from the old-city centroid)
    cx, cy = poly.centroid.x, poly.centroid.y
    bearing = (np.degrees(np.arctan2(d["x"] - cx, d["y"] - cy)) + 360) % 360
    sw = (bearing >= 112.5) & (bearing < 292.5)          # sectors SE, S, SW and W
    ne = (bearing >= 22.5) & (bearing < 112.5)           # sectors NE and E
    q10, q90 = d["LST"].quantile([0.1, 0.9])
    hot, cool = d["LST"] >= q90, d["LST"] <= q10
    out["deciles"] = {"q10": float(q10), "q90": float(q90),
                      "hot_sw_pct": 100 * float(sw[hot].mean()), "hot_built_pct": 100 * float(hw0[hot].mean()),
                      "hot_dist_km": float(d.loc[hot, "DIST"].median() / 1e3),
                      "cool_ne_pct": 100 * float(ne[cool].mean()), "cool_built_pct": 100 * float(hw0[cool].mean()),
                      "cool_elev": float(d.loc[cool, "ELEV"].mean())}

    # ---- named places: mean LST within 300 m (no index classes)
    pls = pl[["name", "kind", "osm_id", "pixels", "lst", "hw"]].sort_values("lst", ascending=False)
    pls.to_csv(ROOT / "results" / "places_lst.csv", index=False)
    air = pl[pl["kind"] == "aerodrome"]
    out["lst_airport"] = float(air["lst"].iloc[0]) if len(air) else float("nan")
    (ROOT / "results" / "describe.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    def thou(v, step):
        return f"{int(round(v / step) * step):,}".replace(",", "{,}")
    mac = {
        "popCommune": thou(out["population"], 1000), "pctOld": f"{out['share65_pct']:.1f}",
        "pctPopulated": f"{out['populated_pct']:.0f}", "popDensMax": thou(out["popdens_max"], 100),
        "lstDense": f"{lst_form['dense']:.1f}", "lstBuilt": f"{lst_form['built']:.1f}",
        "lstOpen": f"{lst_form['open']:.1f}", "lstVeg": f"{lst_form['vegetated']:.1f}",
        "pctOpen": f"{share_form['open']:.0f}", "pctDense": f"{share_form['dense']:.0f}",
        "lstPopWeighted": f"{out['lst_pop_weighted']:.1f}",
        "lstPopGap": f"{out['lst_area_mean'] - out['lst_pop_weighted']:.1f}",
        "oldLst": f"{out['old_city']['lst']:.1f}", "oldPop": thou(out["old_city"]["popdens"], 100),
        "oldHw": f"{out['old_city']['hw']:.1f}", "oldSvf": f"{out['old_city']['svf']:.2f}",
        "oldHighShare": f"{out['old_city']['share_high_vh_pct']:.0f}",
        "oldVhShare": f"{out['old_city']['share_vh_pct']:.0f}",
        "vhUnpopulated": f"{out['vh_unpopulated_pct']:.0f}",
        "corPopLst": f"${'+' if out['r_lst_popdens_populated'] >= 0 else '-'}{abs(out['r_lst_popdens_populated']):.2f}$",
        "vlElev": f"{int(round(out['vl_mean_elev'], -1))}", "vlVegShare": f"{out['vl_vegetated_pct']:.0f}",
    }
    names = {"dense": "Dense", "built": "Built", "vegetated": "Veg", "open": "Open", "old_city": "Old"}
    for k, n in names.items():
        v = out["forms"][k]
        mac.update({f"form{n}Share": f"{v['share_pct']:.1f}" if v["share_pct"] < 1 else f"{v['share_pct']:.0f}",
                    f"form{n}Lst": f"{v['lst']:.1f}", f"form{n}Sd": f"{v['lst_sd']:.1f}",
                    f"form{n}Ndvi": f"{v['ndvi']:.2f}", f"form{n}Svf": f"{v['svf']:.2f}", f"form{n}Hw": f"{v['hw']:.2f}"})
    for k, n in [("open", "Open"), ("dense", "Dense"), ("built", "Built"), ("vegetated", "Veg")]:
        mac[f"rob{n}Lo"], mac[f"rob{n}Hi"] = f"{rob[k].min():.1f}", f"{rob[k].max():.1f}"
    mac["robAllHold"] = "all" if bool(rob["open_hottest"].all() and rob["dense_below_built"].all()) else "not all"
    dq = out["deciles"]
    mac.update({"lstQten": f"{dq['q10']:.1f}", "lstQninety": f"{dq['q90']:.1f}",
                "hotSwShare": f"{dq['hot_sw_pct']:.0f}", "hotBuiltShare": f"{dq['hot_built_pct']:.0f}",
                "coolNeShare": f"{dq['cool_ne_pct']:.0f}", "coolBuiltShare": f"{dq['cool_built_pct']:.0f}",
                "coolElev": f"{int(round(dq['cool_elev'], -1))}", "lstAirport": f"{out['lst_airport']:.1f}"})
    gen = ROOT / "paper" / "generated"
    lines = ["% Generated by analysis/pipeline/p08_describe.py from results/describe.json. Do not edit."]
    lines += [f"\\renewcommand{{\\{k}}}{{{v}}}" for k, v in mac.items()]
    (gen / "numbers_places.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    print(pl.to_string(index=False))


if __name__ == "__main__":
    main()

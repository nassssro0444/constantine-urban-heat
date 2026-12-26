"""Small descriptive numbers quoted in the text, all from the stored tables (no new model is fitted).

Reads data/grid.csv, data/sample.csv, results/heldout_predictions.csv, results/describe.json,
results/revision_results.json, results/acquisition_times.json (azimuth of the sun) and, in data/interim/, bld_frac.tif,
street_cells.tif, elev.tif and osm_named.geojson (old city). Writes results/text_numbers.json.

usage (from the project folder):  python analysis/text_numbers.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
sys.path.insert(0, str(ROOT / "analysis"))
from building_cover import add_cover, layer                           # noqa: E402

MIN_BAND = 50                                                         # pixels of a form needed in a band of elevation
STEEP = 5                                                             # degrees: slopes whose orientation is compared
NEAR = 1000                                                           # m from the center: dense fabric around the old city


def old_city():
    """Polygon of the old city in UTM, as in pipeline/p08_describe.py."""
    utm = Transformer.from_crs("EPSG:4326", "EPSG:32632", always_xy=True).transform
    f = [f for f in json.loads((ROOT / "data" / "interim" / "osm_named.geojson").read_text(encoding="utf-8"))["features"]
         if "vieille ville" in (f["properties"].get("name", "") or "").lower()][0]
    return shapely.transform(shapely.geometry.shape(f["geometry"]), lambda a: np.column_stack(utm(a[:, 0], a[:, 1])))


def aspect(df):
    """Direction (degrees from north) that the slope of every pixel faces, from the elevation used for SLOPE."""
    with rasterio.open(ROOT / "data" / "interim" / "elev.tif") as src:
        south, east = np.gradient(src.read(1).astype("float64"), 30.0)
        r, c = (np.asarray(k, int) for k in rasterio.transform.rowcol(src.transform, df.x.to_numpy(), df.y.to_numpy()))
    assert np.allclose(np.degrees(np.arctan(np.hypot(east, south)))[r, c], df.SLOPE, atol=1e-2)
    return (np.degrees(np.arctan2(-east, south))[r, c] + 360) % 360


def toward(face, slope, sun):
    """How far a slope is turned toward the sun: cosine of the difference in direction times the sine of the slope."""
    return np.cos(np.radians(face - sun)) * np.sin(np.radians(slope))


def correlogram(xy, v, classes):
    """Mean product of the standardized values of all pairs of pixels whose distance falls in each class."""
    z = (v - v.mean()) / v.std()
    tree = cKDTree(xy)
    out = {}
    for lo, hi in classes:
        p = tree.query_pairs(hi, output_type="ndarray")
        p = p[np.hypot(*(xy[p[:, 0]] - xy[p[:, 1]]).T) >= lo]
        out[f"{lo}-{hi}"] = float(np.mean(z[p[:, 0]] * z[p[:, 1]]))
    return out


def ndvi_line(s, block):
    """The line of LST on NDVI in every block: explained variance with the block's own line, and how far the mean LST of the
    block lies from the value given by the line of the four other blocks."""
    own, tested, level = [], [], []
    for b in sorted(block.unique()):
        tr, te = s[block != b], s[block == b]
        k, c = np.polyfit(tr.NDVI, tr.LST, 1)
        e = te.LST - (k * te.NDVI + c)
        own.append(float(te.NDVI.corr(te.LST) ** 2))
        tested.append(float(1 - (e ** 2).sum() / ((te.LST - te.LST.mean()) ** 2).sum()))
        level.append(float(e.mean()))
    return {"r2_own_line": own, "r2_held_out": tested, "level_error": level}


def share_above(pdp, v):
    """Share (%) of the change of a partial dependence curve that lies above its steepest point."""
    x, y = (np.array(pdp["curves"][v][k]) for k in ("x", "pdp"))
    at = np.interp(pdp["shape"][v]["x_steep"], x, y)
    return float(100 * (y[-1] - at) / (y[-1] - y[0]))


def main():
    g = pd.read_csv(ROOT / "data" / "grid.csv")
    s = pd.read_csv(ROOT / "data" / "sample.csv")
    h = pd.read_csv(RES / "heldout_predictions.csv")
    d = json.loads((RES / "describe.json").read_text(encoding="utf-8"))
    res_ = json.loads((RES / "revision_results.json").read_text(encoding="utf-8"))
    form = pd.Series(np.select([g.HW > 0.5, g.HW > 0, g.NDVI > 0.4], ["dense", "built", "vegetated"], "open"))
    for k in ("dense", "built", "vegetated", "open"):                 # same classes as in describe.json
        assert abs(g.LST[form == k].mean() - d["forms"][k]["lst"]) < 1e-9
    assert np.allclose(s[["x", "y"]], h[["x", "y"]])

    top = form[g.NDBI >= g.NDBI.quantile(0.9)]
    slopes = [float(np.polyfit(b.NDVI, b.LST, 1)[0]) for _, b in s.groupby(h.block.values)]
    res = (h.LST_pred - h.LST).values
    dist, near = (a[:, 1] for a in cKDTree(h[["x", "y"]]).query(h[["x", "y"]], k=2))
    steep = 0.81                                                      # SVF at which the partial dependence is steepest
    th = d["form_thresholds"]
    bands = []                                                        # mean LST of each form in 100 m bands of elevation
    lo = (g.ELEV // 100 * 100).astype(int)
    for k in sorted(lo.unique()):
        in_band = lo == k
        n = form[in_band].value_counts()
        bands.append({"from_m": int(k), "pixels": {f: int(c) for f, c in n.items()},
                      **{f: float(g.LST[in_band & (form == f)].mean()) for f in n.index if n[f] >= MIN_BAND}})
    built = form.isin(["dense", "built"])
    cover = add_cover(g[["x", "y"]].copy())["COVER"]                  # 90 m window, as in building_cover.py
    sparse = (form == "built") & (cover < 0.1)
    old = old_city()
    bearing = (np.degrees(np.arctan2(g.x - old.centroid.x, g.y - old.centroid.y)) + 360) % 360
    inside = shapely.contains_xy(old, g.x.to_numpy(), g.y.to_numpy())
    assert inside.sum() == d["old_city"]["pixels"] and abs(g.LST[inside].mean() - d["old_city"]["lst"]) < 1e-9
    around = (form == "dense") & ~inside & (g.DIST < NEAR)            # dense fabric next to the old city
    centres = h.groupby("block")[["x", "y"]].mean()
    d2 = ((g[["x", "y"]].to_numpy()[:, None, :] - centres.to_numpy()[None]) ** 2).sum(2)
    block = centres.index.to_numpy()[d2.argmin(1)]                    # the block whose center is nearest, as in k-means
    # orientation of the slopes, against the mean direction of the sun
    sun = json.loads((RES / "acquisition_times.json").read_text(encoding="utf-8"))["sun_azimuth_mean"]
    face = aspect(g)
    slope = g.SLOPE > STEEP
    se, nw = slope & (face >= 90) & (face < 180), slope & (face >= 270)
    away = pd.qcut(toward(face, g.SLOPE, sun), 5, labels=False)
    fifths = g.LST.groupby([away, form]).mean().unstack()
    # albedo and LST, with NDVI held constant (sampled pixels)
    r = s[["LST", "ALBEDO", "NDVI"]].corr()
    la, ln, an = r.loc["LST", "ALBEDO"], r.loc["LST", "NDVI"], r.loc["ALBEDO", "NDVI"]
    out = {
        "ndbi_mean_by_form": {k: v["ndbi"] for k, v in d["forms"].items()},
        "albedo_mean_by_form": {k: float(v) for k, v in g.ALBEDO.groupby(form).mean().items()},
        "highest_tenth_ndbi_open_pct": float((top == "open").mean() * 100),
        "highest_tenth_ndbi_buildings_pct": float(top.isin(["dense", "built"]).mean() * 100),
        "ndvi_slope_by_block": slopes,
        "residual_nearest_neighbour_r": float(np.corrcoef(res, res[near])[0, 1]),
        "svf_steep": steep,
        "svf_above_steep_pct_by_form": {k: float(v) for k, v in (g.SVF > steep).groupby(form).mean().mul(100).items()},
        "threshold_pairs": len(th),
        "pairs_vegetation_coolest": sum(t["vegetated"] < min(t["dense"], t["built"], t["open"]) for t in th),
        "pairs_vegetation_below_built": sum(t["vegetated"] < t["built"] for t in th),
        "pairs_dense_below_vegetation": [[t["hw"], t["ndvi"], t["vegetated"] - t["dense"]] for t in th if t["dense"] < t["vegetated"]],
        "elevation_mean_by_form": {k: float(v) for k, v in g.ELEV.groupby(form).mean().items()},
        "elevation_min_max_m": [float(g.ELEV.min()), float(g.ELEV.max())],
        "sample_block_sizes": [int(n) for n in h.block.value_counts().sort_index()],
        "vegetation_above_900m_pct": float((g.ELEV[form == "vegetated"] > 900).mean() * 100),
        "lst_by_elevation_band": bands,
        "bands_open_built_dense_in_order": sum(b["open"] > b["built"] > b["dense"] for b in bands if "dense" in b),
        "bands_with_all_three": sum("dense" in b for b in bands),
        "band_min_pixels": MIN_BAND,
        "built_up_minus_open": float(g.LST[built].mean() - g.LST[form == "open"].mean()),
        "built_up_minus_vegetated": float(g.LST[built].mean() - g.LST[form == "vegetated"].mean()),
        "built_up_minus_unbuilt": float(g.LST[built].mean() - g.LST[~built].mean()),
        "less_dense_minus_open": float(g.LST[form == "built"].mean() - g.LST[form == "open"].mean()),
        "buildings_cover_km2": float(layer(g, "bld_frac").sum() * 900 / 1e6),
        "cover_mean_pct_by_form": {k: float(100 * v) for k, v in cover.groupby(form).mean().items()},
        "less_dense_cover_below_10_pct": float(100 * sparse.sum() / (form == "built").sum()),
        "lst_less_dense_cover_10_or_more": float(g.LST[(form == "built") & ~sparse].mean()),
        "dense_around_old_city": {"within_m": NEAR, "pixels": int(around.sum()), "lst": float(g.LST[around].mean()),
                                  "hw": float(g.HW[around].mean()), "old_city_lst": float(g.LST[inside].mean()),
                                  "old_city_hw": float(g.HW[inside].mean())},
        "built_up_without_street_pct": float(100 * (layer(g, "street_cells") < 1)[built].mean()),
        "all_pixels_pct": {"with_buildings": float(100 * built.mean()),
                           "southeast_to_west": float(100 * ((bearing >= 112.5) & (bearing < 292.5)).mean()),
                           "northeast_and_east": float(100 * ((bearing >= 22.5) & (bearing < 112.5)).mean())},
        "slopes": {"steeper_than_deg": STEEP, "share_of_pixels_pct": float(100 * slope.mean()), "sun_azimuth_mean": sun,
                   "lst_facing_east_to_south": float(g.LST[se].mean()), "lst_facing_west_to_north": float(g.LST[nw].mean()),
                   "ndvi_facing_east_to_south": float(g.NDVI[se].mean()), "ndvi_facing_west_to_north": float(g.NDVI[nw].mean()),
                   "residual_r_with_exposure": float(np.corrcoef(res, toward(aspect(s), s.SLOPE, sun))[0, 1]),
                   "fifths_open_built_dense_in_order": int((fifths.open.gt(fifths.built) & fifths.built.gt(fifths.dense)).sum())},
        "block_area_km2": [float(x) for x in np.bincount(block)[1:] * 900 / 1e6],
        "nearest_neighbour_median_m": float(np.median(dist)),
        "residual_r_by_distance_m": correlogram(h[["x", "y"]].to_numpy(), res, ((300, 500), (2000, 3000))),
        "ndvi_line": ndvi_line(s, h.block),
        "lst_albedo": {"r": float(la), "r_albedo_ndvi": float(an), "sampled_pixels": len(s),
                       "r_with_ndvi_held_constant": float((la - ln * an) / np.sqrt((1 - ln ** 2) * (1 - an ** 2)))},
        "built_minus_open_above_900m": [b["built"] - b["open"] for b in bands if b["from_m"] >= 900 and "built" in b and "open" in b],
        "ndvi_mean_above_800m": float(g.NDVI[g.ELEV > 800].mean()),
        "ndvi_mean_up_to_800m": float(g.NDVI[g.ELEV <= 800].mean()),
        "lst_ndvi_r_open": float(np.corrcoef(g.LST[form == "open"], g.NDVI[form == "open"])[0, 1]),
        "predictor_correlations_sample": {f"{a}-{b}": float(s[a].corr(s[b])) for a, b in (
            ("NDVI", "ISA"), ("NDVI", "NDBI"), ("ISA", "NDBI"), ("HW", "SVF"), ("NDBI", "HW"), ("NDBI", "SVF"))},
        "curves": {v: {"steep": res_["pdp"]["shape"][v]["x_steep"],
                       "share_of_change_above_steep_pct": share_above(res_["pdp"], v)} for v in res_["pdp"]["curves"]},
    }
    (RES / "text_numbers.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

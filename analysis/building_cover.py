"""Do SVF and H/W carry more than the amount of building?

SVF and H/W are closely tied to the share of the ground covered by buildings (building cover). This script
 1. evaluates two more Random Forests on the same sampled pixels, spatial blocks and nested tuning as
    analysis/revision_analyses.py: "cover" (building cover in the 90 x 90 m window replaces SVF and H/W) and "all_cover"
    (the nine predictors plus building cover), and compares them with the two forests of the paper (all predictors;
    without SVF and H/W) over all held-out pixels and over the held-out pixels with buildings in their window;
 2. repeats "cover" with building cover measured in windows of 30 to 330 m, with the hyperparameters chosen for 90 m;
 3. compares built-up land with higher and lower H/W at the same building cover and distance to the center: the built-up
    pixels of the commune are divided into cells by building cover (ten classes with the same number of pixels) and by
    distance to the center (rings of 1 km), and in each cell of at least 90 pixels the mean LST of the third with the
    lowest H/W is compared with that of the third with the highest. Repeated with building cover in the 210 m window
    matched as well, and with squares of 1 km in place of the rings, so that only pixels of the same place are compared.

What it shows: most of what SVF and H/W add to the model is the amount of building (parts 1 and 2: in windows of 150 m
or more, building cover alone does as well, also on built-up pixels), but at equal building cover and distance LST is
lower where H/W is high, and the more so the denser the building (part 3). At equal building cover, land with a higher H/W
has taller buildings as well as narrower streets, so the comparison does not isolate the streets.

Reads data/sample.csv, data/grid.csv, results/heldout_predictions.csv, results/revision_results.json and, in data/interim/,
bld_frac.tif, bld_height.tif and street_width.tif (the parts of H/W). Writes results/building_cover.json.

usage (from the project folder):  python analysis/building_cover.py --workers 5 --n-jobs 2      (about 16 minutes)
       with --keep-models, part 1 is taken from the stored results/building_cover.json          (about 1 minute)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import revision_analyses as R                                         # noqa: E402

OUT = ROOT / "results" / "building_cover.json"
NO_MORPH = [v for v in R.PREDICTORS if v not in R.MORPHOLOGY]
MODELS = {"cover": NO_MORPH + ["COVER"], "all_cover": R.PREDICTORS + ["COVER"]}
WINDOWS = (1, 3, 5, 7, 11)                                            # pixels of 30 m
CLASSES, CELL = 10, 90
SQUARE, SQUARE_CELL = 1000, 30                                        # m; the cells are smaller in squares than in rings
COLUMNS = ["LST", "COVER", "DIST", "ELEV", "NDBI", "NDVI", "ALBEDO", "HW", "HEIGHT", "WIDTH"]


def add_cover(df, window=3):
    """Share of the ground covered by buildings in a window of window x window pixels (3: the 90 m window of H/W)."""
    with rasterio.open(ROOT / "data" / "interim" / "bld_frac.tif") as src:
        share = uniform_filter(np.nan_to_num(src.read(1).astype("float64")), size=window, mode="constant")
        r, c = rasterio.transform.rowcol(src.transform, df["x"].to_numpy(), df["y"].to_numpy())
    df["COVER"] = np.clip(share[np.asarray(r, int), np.asarray(c, int)], 0, 1)
    return df


def layer(df, name):
    """Value of a 30 m raster of data/interim at every pixel of the table."""
    with rasterio.open(ROOT / "data" / "interim" / f"{name}.tif") as src:
        r, c = rasterio.transform.rowcol(src.transform, df["x"].to_numpy(), df["y"].to_numpy())
        return src.read(1)[np.asarray(r, int), np.asarray(c, int)].astype("float64")


def load(window=3):
    s = add_cover(pd.read_csv(ROOT / "data" / "sample.csv"), window)
    h = pd.read_csv(ROOT / "results" / "heldout_predictions.csv")
    assert np.allclose(s[["x", "y", "LST"]], h[["x", "y", "LST"]])
    s["block"], s["pred_all"] = h["block"], h["LST_pred"]
    return s


def task(job):
    """One model on one held-out block: tuned on the four training blocks, refitted on them, tested on the fifth."""
    name, cols, block, params, n_jobs, window = job
    args = SimpleNamespace(quick=False, n_jobs=n_jobs)
    df = load(window)
    tr, te = df["block"] != block, df["block"] == block
    if params is None:
        params, _ = R.tune(df.loc[tr].reset_index(drop=True), cols, args)
    m = R.make_rf(args, params, len(cols)).fit(df.loc[tr, cols], df.loc[tr, "LST"])
    return name, int(block), params, m.predict(df.loc[te, cols])


def predict(jobs, df, workers, t0):
    pred, params = {}, {}
    with ProcessPoolExecutor(workers) as ex:
        for name, b, p, yhat in ex.map(task, jobs):
            pred.setdefault(name, np.full(len(df), np.nan))[(df["block"] == b).to_numpy()] = yhat
            params.setdefault(name, {})[b] = p
            print(f"[{time.time() - t0:5.0f} s] {name} block {b}: {p}", flush=True)
    return pred, params


def scores(df, p, blocks, params=None):
    built = (df["HW"] > 0).to_numpy()
    rows = []
    for b in blocks:
        i = (df["block"] == b).to_numpy()
        rows.append({"block": int(b), "params": (params or {}).get(b), **R.metrics(df["LST"][i], p[i]),
                     **{"built_" + m: v for m, v in R.metrics(df["LST"][i & built], p[i & built]).items()}})
    return {"per_block": rows, **{m: {"mean": float(np.mean([r[m] for r in rows])), "sd": float(np.std([r[m] for r in rows], ddof=1))}
                                  for m in ("r2", "rmse", "mae", "built_r2", "built_rmse", "built_mae")}}


def models(df, blocks, stored, a, t0):
    jobs = [("no_morph", NO_MORPH, r["block"], r["params"], a.n_jobs, 3) for r in stored["cv_per_block"]["rfnm"]]
    jobs += [(k, cols, b, None, a.n_jobs, 3) for k, cols in MODELS.items() for b in blocks]
    pred, params = predict(jobs, df, a.workers, t0)
    out = {"no_morph": scores(df, pred["no_morph"], blocks, params["no_morph"]),
           "all": scores(df, df["pred_all"].to_numpy(), blocks),
           **{k: scores(df, pred[k], blocks, params[k]) for k in MODELS}}
    for k, s in (("no_morph", "rfnm"), ("all", "rf")):                # the two forests of the paper come out as stored
        for r, q in zip(out[k]["per_block"], stored["cv_per_block"][s]):
            assert r["block"] == q["block"] and abs(r["rmse"] - q["rmse"]) < 2e-3, (k, r["rmse"], q["rmse"])
    return out


def matched(g, centres):
    """LST of the lowest minus the highest third of H/W in cells of equal building cover and distance to the center."""
    g = add_cover(g[g["HW"] > 0].copy())
    g["HEIGHT"], g["WIDTH"] = layer(g, "bld_height"), layer(g, "street_width")
    assert np.allclose(g["HEIGHT"] / np.maximum(g["WIDTH"], 5.0), g["HW"], atol=1e-3)
    g["wide"] = add_cover(g[["x", "y"]].copy(), 7)["COVER"]
    g["class"], g["class_wide"] = (pd.qcut(g[c].rank(method="first"), CLASSES, labels=False) for c in ("COVER", "wide"))
    g["km"] = (g["DIST"] // 1000).astype(int)
    g["col"], g["row"] = (g["x"] // SQUARE).astype(int), (g["y"] // SQUARE).astype(int)
    d2 = ((g[["x", "y"]].to_numpy()[:, None, :] - centres.to_numpy()[None]) ** 2).sum(2)
    g["block"] = centres.index.to_numpy()[d2.argmin(1)]               # the block whose center is nearest, as in k-means

    def cells(d, by, least=CELL):
        """Mean of every column in the lowest (_lo) and in the highest (_hi) third of H/W, and their difference."""
        out = []
        for _, c in d.groupby(by):
            if len(c) >= least:
                third = pd.qcut(c["HW"].rank(method="first"), 3, labels=False)
                lo, hi = c.loc[third == 0, COLUMNS].mean(), c.loc[third == 2, COLUMNS].mean()
                out.append({"n": len(c), "class": int(c["class"].iloc[0]), "km": int(c["km"].min()), **(lo - hi).to_dict(),
                            **lo.add_suffix("_lo").to_dict(), **hi.add_suffix("_hi").to_dict()})
        return pd.DataFrame(out)

    def mean(c, v="LST"):
        return float(np.average(c[v], weights=c["n"]))
    c = cells(g, ["class", "km"])
    w = cells(g, ["class", "class_wide", "km"])
    q = cells(g, ["class", "col", "row"], SQUARE_CELL)
    from_ = [float(x) for x in g.groupby("class")["COVER"].min()]
    half = CLASSES // 2
    o = c[c["LST"] <= 0]                                              # cells in which the highest third is not the cooler one
    return {"classes": CLASSES, "ring_m": 1000, "pixels_built_up": len(g), "pixels_compared": int(c["n"].sum()), "cells": len(c),
            "cover_class_from": from_,
            "difference": mean(c), "share_of_pixels_same_sign_pct": float(100 * np.average(c["LST"] > 0, weights=c["n"])),
            "other_sign": {"cells": len(o), "within_2km_pct": float(100 * o["n"][o["km"] < 2].sum() / o["n"].sum()),
                           "cover": float(np.average((o["COVER_lo"] + o["COVER_hi"]) / 2, weights=o["n"])),
                           "ndvi_low_minus_high": mean(o, "NDVI")},
            "by_ring_km": {int(k): mean(x) for k, x in c.groupby("km")},
            "by_class": [mean(x) for _, x in c.groupby("class")],
            "by_block": {int(b): mean(cells(x, ["class", "km"])) for b, x in g.groupby("block")},
            "left_over": {v: mean(c, v) for v in ("COVER", "DIST", "ELEV", "NDBI", "NDVI", "ALBEDO")},
            "hw_low": mean(c, "HW_lo"), "hw_high": mean(c, "HW_hi"),
            "height_m": {"hw_low": mean(c, "HEIGHT_lo"), "hw_high": mean(c, "HEIGHT_hi")},
            "street_width_m": {"hw_low": mean(c, "WIDTH_lo"), "hw_high": mean(c, "WIDTH_hi")},
            "difference_only_cover_matched": mean(cells(g, ["class"])),
            "difference_wide_cover_matched_too": mean(w), "cells_wide": len(w),
            "wide_by_half": {"cover_from": from_[half], "below": mean(w[w["class"] < half]), "above": mean(w[w["class"] >= half])},
            "squares": {"side_m": SQUARE, "least_pixels": SQUARE_CELL, "cells": len(q), "pixels_compared": int(q["n"].sum()),
                        "difference": mean(q), "by_class": [mean(x) for _, x in q.groupby("class")]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--keep-models", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    df = load()
    stored = json.loads((ROOT / "results" / "revision_results.json").read_text(encoding="utf-8"))
    blocks = sorted(int(b) for b in df["block"].unique())
    m = json.loads(OUT.read_text(encoding="utf-8"))["models"] if a.keep_models else models(df, blocks, stored, a, t0)
    out = {"cover_window_m": 90, "pixels": len(df), "pixels_built_up": int((df["HW"] > 0).sum()), "models": m, "gain": {}}
    for x, y in (("no_morph", "all"), ("no_morph", "cover"), ("cover", "all"), ("cover", "all_cover"), ("all", "all_cover")):
        for k in ("rmse", "built_rmse"):
            d = [p[k] - q[k] for p, q in zip(m[x]["per_block"], m[y]["per_block"])]
            out["gain"][f"{x}->{y} {k}"] = {"mean": float(np.mean(d)), "blocks_better": int(sum(v > 0 for v in d)), "per_block": d}

    params = {r["block"]: r["params"] for r in m["cover"]["per_block"]}
    pred, _ = predict([(str(30 * w), MODELS["cover"], b, params[b], a.n_jobs, w) for w in WINDOWS for b in blocks], df, a.workers, t0)
    out["cover_by_window_m"] = {k: {q: v[q]["mean"] for q in ("rmse", "built_rmse")}
                                for k, v in ((k, scores(df, p, blocks)) for k, p in pred.items())}
    assert abs(out["cover_by_window_m"]["90"]["rmse"] - m["cover"]["rmse"]["mean"]) < 2e-3
    out["r_sample"] = {"SVF-COVER": float(df["SVF"].corr(df["COVER"])), "HW-COVER": float(df["HW"].corr(df["COVER"]))}
    out["matched"] = matched(pd.read_csv(ROOT / "data" / "grid.csv"), df.groupby("block")[["x", "y"]].mean())
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")

    for k, v in m.items():
        print(f"{k:10s} R2 {v['r2']['mean']:.3f}  RMSE {v['rmse']['mean']:.3f}  MAE {v['mae']['mean']:.3f} | built-up "
              f"R2 {v['built_r2']['mean']:.3f} RMSE {v['built_rmse']['mean']:.3f}")
    for k, v in out["gain"].items():
        print(f"{k:32s} {v['mean']:+.3f}  better in {v['blocks_better']} of 5")
    print("cover by window (m):", {k: (round(v["rmse"], 3), round(v["built_rmse"], 3)) for k, v in out["cover_by_window_m"].items()})
    print("matched:", json.dumps(out["matched"], default=float))
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

"""Does the score on held-out blocks depend on the training pixels that lie next to them?

The five spatial blocks of analysis/revision_analyses.py touch each other, so a held-out pixel near a limit can have
training pixels close by. Here the three Random Forests that matter for the paper (all nine predictors; without SVF and
H/W; building cover in their place) are fitted again after leaving out the training pixels closer than 300 m or 1 km to a
held-out pixel. The blocks, the held-out pixels and the hyperparameters are those already stored; with no buffer the
stored scores must come out again.

Reads data/sample.csv, results/heldout_predictions.csv (blocks), results/revision_results.json and
results/building_cover.json (hyperparameters and scores), data/interim/bld_frac.tif. Writes results/buffer_test.json.

usage (from the project folder):  python analysis/buffer_test.py --n-jobs 8          (about one minute)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
import building_cover as C                                            # noqa: E402
import revision_analyses as R                                         # noqa: E402

BUFFERS = (0, 300, 1000)                                              # m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-jobs", type=int, default=8)
    a = ap.parse_args()
    args, t0 = SimpleNamespace(quick=False, n_jobs=a.n_jobs), time.time()
    df = C.load()
    stored = json.loads((ROOT / "results" / "revision_results.json").read_text(encoding="utf-8"))["cv_per_block"]
    cover = json.loads((ROOT / "results" / "building_cover.json").read_text(encoding="utf-8"))["models"]["cover"]["per_block"]
    models = {"all": (R.PREDICTORS, stored["rf"]), "no_morph": (C.NO_MORPH, stored["rfnm"]), "cover": (C.MODELS["cover"], cover)}
    xy = df[["x", "y"]].to_numpy()
    out = {"buffers_m": list(BUFFERS), "training_pixels": {}, "models": {}}
    for buffer in BUFFERS:
        train = {}
        for b in sorted(df["block"].unique()):
            te = (df["block"] == b).to_numpy()
            near = cKDTree(xy[te]).query(xy)[0] < buffer              # closer than the buffer to a held-out pixel
            train[b] = ~te & ~near
        out["training_pixels"][str(buffer)] = [int(t.sum()) for t in train.values()]
        for name, (cols, rows) in models.items():
            res = []
            for r in rows:
                te, tr = (df["block"] == r["block"]).to_numpy(), train[r["block"]]
                m = R.make_rf(args, r["params"], len(cols)).fit(df.loc[tr, cols], df.loc[tr, "LST"])
                q = {"block": int(r["block"]), **R.metrics(df.loc[te, "LST"], m.predict(df.loc[te, cols]))}
                if buffer == 0:
                    assert abs(q["rmse"] - r["rmse"]) < 2e-3, (name, q["rmse"], r["rmse"])
                res.append(q)
            out["models"].setdefault(name, {})[str(buffer)] = {
                "per_block": res, **{m: {"mean": float(np.mean([q[m] for q in res])), "sd": float(np.std([q[m] for q in res], ddof=1))}
                                     for m in ("r2", "rmse", "mae")}}
            s = out["models"][name][str(buffer)]
            print(f"[{time.time() - t0:4.0f} s] buffer {buffer:4d} m  {name:9s} R2 {s['r2']['mean']:.3f} +/- {s['r2']['sd']:.3f}  "
                  f"RMSE {s['rmse']['mean']:.3f}", flush=True)
    for buffer in map(str, BUFFERS):
        g = [n["rmse"] - f["rmse"] for n, f in zip(out["models"]["no_morph"][buffer]["per_block"], out["models"]["all"][buffer]["per_block"])]
        out.setdefault("gain_of_svf_and_hw_rmse", {})[buffer] = {"mean": float(np.mean(g)), "blocks_better": int(sum(x > 0 for x in g))}
    (ROOT / "results" / "buffer_test.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["gain_of_svf_and_hw_rmse"]), out["training_pixels"])


if __name__ == "__main__":
    main()

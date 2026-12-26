"""Analyses for the Constantine land surface temperature paper.

Produces every number marked \\pending{...} in paper/numbers.tex, plus three figures,
from two tables exported from the authors' GIS / Earth Engine workflow.

INPUTS (CSV, one row per 30 m pixel)
  sample.csv  the pixels used to train the model (the draft used 6000), columns:
      x, y            projected coordinates in metres (UTM 32N)
      block           spatial block id (1..5) used in the cross-validation;
                      if absent, five blocks are made by k-means on (x, y) and the paper must say so
      LST             mean summer LST, degC (observed)
      NDVI, NDBI, ALBEDO, ISA, ELEV, SLOPE, SVF, HW, DIST   the nine predictors
  grid.csv    (optional) every pixel of the study area, same columns without 'block', plus
      POPDENS         population density, inhabitants per km2
      SOCVULN         social vulnerability index, 0-1
  Without grid.csv the HVI part is skipped (its macros stay \\pending).

OUTPUTS
  results/revision_results.json          every computed value (the result file)
  paper/generated/numbers_data.tex       \\renewcommand for each macro (read by main.tex)
  paper/figures/generated/fig_performance.pdf, fig_partial_dependence.pdf, fig_hvi_components.pdf

USAGE
  python analysis/revision_analyses.py --sample data/sample.csv --grid data/grid.csv
  (add --n-jobs 4 or more to use more CPU cores; --quick for a fast test of the pipeline)
  python analysis/revision_analyses.py --sample data/sample.csv --pdp-only
  recomputes only the partial dependence of the stored final model (about one minute) and changes nothing else
  in results/revision_results.json.
  The nested tuning fits about 1,200 forests of 500 trees: expect tens of minutes to a few hours,
  depending on the computer.

Settings that the authors must check are in the SETTINGS block below.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import partial_dependence
from sklearn.linear_model import LinearRegression

# ----------------------------------------------------------------------------- SETTINGS
PREDICTORS = ["NDVI", "NDBI", "HW", "ISA", "ELEV", "SVF", "DIST", "SLOPE", "ALBEDO"]
MORPHOLOGY = ["SVF", "HW"]
GROUPS = {"VegGroup": ["NDVI", "ISA"], "MorphGroup": ["SVF", "HW"]}
N_TREES = 500                                          # fixed (authors' answer M8)
# Grid searched inside the training blocks only (nested spatial CV; authors' answer M8):
# 3 depths x 3 leaf sizes x 3 split sizes = 27 combinations
GRID = [dict(max_depth=d, min_samples_leaf=l, max_features=f)
        for d in (8, 12, 16) for l in (1, 3, 5) for f in ("third", "half", "all")]
QUICK_GRID = [dict(max_depth=12, min_samples_leaf=3, max_features="third"),
              dict(max_depth=8, min_samples_leaf=5, max_features="all")]
SEED = 42                                              # same seed for sample, blocks and forest (M8)
N_PERM_REPEATS = 10
PDP_VARS = ["NDVI", "NDBI", "HW", "SVF", "ELEV", "ALBEDO"]
PDP_LABELS = {"NDVI": "NDVI", "NDBI": "NDBI", "HW": "H/W ratio", "SVF": "Sky view factor",
              "ELEV": "Elevation (m)", "ALBEDO": "Albedo"}
# HVI weights (Table 3 of the paper)
W_DIM = np.array([1 / 3, 1 / 3, 1 / 3])             # E, S, (1 - C)
W_S = {"POPDENS": 0.60, "SOCVULN": 0.40}
W_C = {"NDVI": 0.40, "SVF": 0.35, "PROX": 0.25}
N_WEIGHT_SETS = 1000
DIRICHLET_CONCENTRATION = 50.0
CLASS_NAMES = ["VL", "L", "M", "H", "VH"]          # macro infixes: Very Low ... Very High


def proximity(dist: np.ndarray) -> np.ndarray:
    """Adaptive-capacity proxy for access to services: 1 - normalized distance (confirmed, answer M14)."""
    return 1.0 - minmax(dist)
# -----------------------------------------------------------------------------


def minmax(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    lo, hi = np.nanmin(a), np.nanmax(a)
    return (a - lo) / (hi - lo) if hi > lo else np.zeros_like(a)


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {"r2": 1 - ss_res / ss_tot, "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "mae": float(np.mean(np.abs(y - p)))}


def n_split(choice, p):
    """Number of predictors tried at each split, for p predictors."""
    return {"third": max(1, round(p / 3)), "half": max(1, p // 2), "all": p}[choice]


def make_rf(args, params, n_pred, seed=SEED):
    return RandomForestRegressor(n_estimators=100 if args.quick else N_TREES, random_state=seed,
                                 n_jobs=args.n_jobs, max_depth=params["max_depth"],
                                 min_samples_leaf=params["min_samples_leaf"],
                                 max_features=n_split(params["max_features"], n_pred))


def tune(df, cols, args):
    """Leave-one-block-out grid search on the blocks present in df (never sees the outer test block).
    Returns the combination with the lowest mean RMSE over the inner held-out blocks."""
    blocks = sorted(df["block"].unique())
    best, best_rmse = None, np.inf
    for params in (QUICK_GRID if args.quick else GRID):
        rmses = []
        for b in blocks:
            tr, te = df["block"] != b, df["block"] == b
            m = make_rf(args, params, len(cols)).fit(df.loc[tr, cols], df.loc[tr, "LST"])
            rmses.append(metrics(df.loc[te, "LST"], m.predict(df.loc[te, cols]))["rmse"])
        if np.mean(rmses) < best_rmse:
            best, best_rmse = params, float(np.mean(rmses))
    return dict(best), best_rmse


def tuned_rf(cols):
    """Factory: tune on the training rows only, then refit on all of them."""
    def fit(dtrain, args):
        params, _ = tune(dtrain, cols, args)
        model = make_rf(args, params, len(cols)).fit(dtrain[cols], dtrain["LST"])
        model.chosen_params_ = params
        return model
    return fit


def linear(cols):
    def fit(dtrain, args):
        return LinearRegression().fit(dtrain[cols], dtrain["LST"])
    return fit


def cross_validate(df, args):
    blocks = sorted(df["block"].unique())
    no_morph = [v for v in PREDICTORS if v not in MORPHOLOGY]
    models = {
        "lin": (["NDVI"], linear(["NDVI"])),
        "ols": (PREDICTORS, linear(PREDICTORS)),
        "rfnm": (no_morph, tuned_rf(no_morph)),
        "rf": (PREDICTORS, tuned_rf(PREDICTORS)),
    }
    per_block = {m: [] for m in models}
    pooled = np.full(len(df), np.nan)
    perm = {v: [] for v in PREDICTORS + list(GROUPS)}
    rng = np.random.default_rng(SEED)
    for b in blocks:
        tr, te = df["block"] != b, df["block"] == b
        for name, (cols, fitter) in models.items():
            model = fitter(df.loc[tr].reset_index(drop=True), args)
            pred = model.predict(df.loc[te, cols])
            row = {"block": int(b), **metrics(df.loc[te, "LST"], pred)}
            if hasattr(model, "chosen_params_"):
                row["params"] = model.chosen_params_
            per_block[name].append(row)
            if name == "rf":
                pooled[te.to_numpy()] = pred
                base = metrics(df.loc[te, "LST"], pred)["rmse"]
                xte = df.loc[te, PREDICTORS].copy()
                for key in PREDICTORS + list(GROUPS):
                    cols_p = GROUPS.get(key, [key])
                    incs = []
                    for _ in range(N_PERM_REPEATS):
                        xp = xte.copy()
                        idx = rng.permutation(len(xp))
                        xp[cols_p] = xte[cols_p].to_numpy()[idx]  # same permutation for a group
                        incs.append(metrics(df.loc[te, "LST"], model.predict(xp))["rmse"] - base)
                    perm[key].append(float(np.mean(incs)))
        print(f"  block {b} done")
    summary = {}
    for name, rows in per_block.items():
        summary[name] = {k: {"mean": float(np.mean([r[k] for r in rows])),
                             "sd": float(np.std([r[k] for r in rows], ddof=1))} for k in ("r2", "rmse", "mae")}
    d_rmse = [a["rmse"] - b["rmse"] for a, b in zip(per_block["rfnm"], per_block["rf"])]
    summary["morph_gain_rmse"] = float(np.mean(d_rmse))
    summary["morph_blocks_better"] = int(sum(d > 0 for d in d_rmse))
    summary["rf_pooled"] = metrics(df["LST"], pooled)
    return summary, per_block, pooled, {k: float(np.mean(v)) for k, v in perm.items()}


def fit_full(df, args):
    """Final model: tuned by leave-one-block-out on all five blocks, then fitted on all pixels."""
    params, cv_rmse = tune(df, PREDICTORS, args)
    rf = make_rf(args, params, len(PREDICTORS)).fit(df[PREDICTORS], df["LST"])
    imp = rf.feature_importances_
    final = {**params, "n_split": n_split(params["max_features"], len(PREDICTORS)), "tuning_rmse": cv_rmse}
    return rf, dict(zip(PREDICTORS, (imp / imp.max()).tolist())), final


def pdp_summary(rf, df):
    """Partial dependence: one predictor is set to each value of a grid for all sampled pixels, the others keep their
    own values, and the predictions are averaged. This is method="brute" in scikit-learn; its default for forests is
    another method ("recursion"), which weights the branches of the trees by the training pixels; the two differ when
    predictors are correlated, as here."""
    out, curves = {"method": "brute"}, {}
    for v in PDP_VARS:
        res = partial_dependence(rf, df[PREDICTORS], [v], percentiles=(0.05, 0.95),
                                 grid_resolution=50, kind="average", method="brute")
        grid = np.asarray(res["grid_values"][0])
        avg = np.asarray(res["average"][0])
        curves[v] = (grid, avg)
    g, a = curves["NDVI"]
    out["ndvi_slope_per_0p1"] = float(-np.polyfit(g, a, 1)[0] * 0.1)   # decrease per +0.1
    g, a = curves["ELEV"]
    out["elev_lapse_per_km"] = float(-np.polyfit(g, a, 1)[0] * 1000)   # decrease per km
    g, a = curves["HW"]
    if g.min() <= 0.2 and g.max() >= 1.5:
        out["hw_rise_0p2_to_1p5"] = float(np.interp(1.5, g, a) - np.interp(0.2, g, a))
    # shape of every curve over the 5th-95th percentile range: total change, where the curve is steepest,
    # and the predictor value by which 90% of the total change is reached
    shape = {}
    for v, (g, a) in curves.items():
        sm = np.convolve(a, np.ones(3) / 3, mode="same")
        sm[0], sm[-1] = a[0], a[-1]
        grad = np.gradient(sm, g)
        change = float(a[-1] - a[0])
        frac = (a - a[0]) / change if change != 0 else np.zeros_like(a)
        shape[v] = {"start": float(a[0]), "end": float(a[-1]), "change": change,
                    "min": float(a.min()), "max": float(a.max()),
                    "x_steep": float(g[np.argmax(np.abs(grad))]),
                    "x_90": float(g[np.argmax(frac >= 0.9)]) if change != 0 else float(g[0]),
                    "x_lo": float(g[0]), "x_hi": float(g[-1])}
    out["shape"] = shape
    out["curves"] = {v: {"x": g.tolist(), "pdp": a.tolist()} for v, (g, a) in curves.items()}
    return out, curves


def pdp_only(df, args, path):
    """Refit the final model with its stored hyperparameters, check that it is the same model, and replace the partial
    dependence in the result file. Everything else in the file stays as it is."""
    res = json.loads(path.read_text(encoding="utf-8"))
    if res["settings"]["quick"] or res["n_sample"] != len(df):
        raise SystemExit("the result file was made with other settings or pixels")
    rf = make_rf(args, res["final_model"], len(PREDICTORS)).fit(df[PREDICTORS], df["LST"])
    imp = rf.feature_importances_ / rf.feature_importances_.max()
    if not np.allclose(imp, [res["impurity"][v] for v in PREDICTORS], rtol=0, atol=1e-9):
        raise SystemExit("the refitted forest is not the stored final model")
    old = res["pdp"]["shape"]
    res["pdp"], _ = pdp_summary(rf, df)
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for v, s in res["pdp"]["shape"].items():
        print(f"{v:7s} change {old[v]['change']:+.3f} -> {s['change']:+.3f}   steepest at {old[v]['x_steep']:.3f} -> "
              f"{s['x_steep']:.3f}   90% reached at {old[v]['x_90']:.3f} -> {s['x_90']:.3f}")


def hvi_components(grid, e_lst, w_s=None, w_c=None):
    w_s = w_s or W_S
    w_c = w_c or W_C
    E = minmax(e_lst)
    S = w_s["POPDENS"] * minmax(grid["POPDENS"]) + w_s["SOCVULN"] * minmax(grid["SOCVULN"])
    C = (w_c["NDVI"] * minmax(grid["NDVI"]) + w_c["SVF"] * minmax(grid["SVF"])
         + w_c["PROX"] * proximity(grid["DIST"].to_numpy()))
    return E, S, C


def hvi_from(E, S, C, w_dim=W_DIM):
    return (w_dim[0] * E + w_dim[1] * S + w_dim[2] * (1 - C)) / w_dim.sum()


def quintiles(h):
    return pd.qcut(pd.Series(h).rank(method="first"), 5, labels=False).to_numpy()


def hvi_analysis(grid, rf, args):
    pred = rf.predict(grid[PREDICTORS])
    E, S, C = hvi_components(grid, pred)
    ref = hvi_from(E, S, C)
    cls = quintiles(ref)
    out = {"classes": {}}
    pop = grid["POPDENS"].to_numpy()
    for k, name in enumerate(CLASS_NAMES):
        m = cls == k
        # Table of HVI classes: LST is the PREDICTED LST (the exposure E), as in the draft (answer M16);
        # the observed LST of each class is kept in the result file for the text if needed.
        out["classes"][name] = {
            "lst": float(pred[m].mean()), "min": float(pred[m].min()), "max": float(pred[m].max()),
            "lst_obs": float(grid.loc[m, "LST"].mean()), "lst_obs_min": float(grid.loc[m, "LST"].min()),
            "lst_obs_max": float(grid.loc[m, "LST"].max()), "ndvi": float(grid.loc[m, "NDVI"].mean()),
            "hw": float(grid.loc[m, "HW"].mean()), "pop": float(pop[m].mean()),
            "E": float(E[m].mean()), "S": float(S[m].mean()), "C": float(C[m].mean())}
    out["pop_share_top_two"] = float(pop[cls >= 3].sum() / pop.sum() * 100)
    out["pop_share_vh"] = float(pop[cls == 4].sum() / pop.sum() * 100)
    out["lst_gap_classes"] = out["classes"]["VH"]["lst"] - out["classes"]["VL"]["lst"]
    out["_map"] = pd.DataFrame({"x": grid["x"], "y": grid["y"], "LST_pred": pred, "HVI": ref, "class": cls + 1,
                                "E": E, "S": S, "C": C})            # saved as results/hvi_grid.csv (maps)

    rng = np.random.default_rng(SEED)
    rhos, changed, kept = [], [], []
    n_sets = 50 if args.quick else N_WEIGHT_SETS
    s_keys, c_keys = list(W_S), list(W_C)
    for _ in range(n_sets):
        wd = rng.dirichlet(DIRICHLET_CONCENTRATION * W_DIM / W_DIM.sum())
        ws = dict(zip(s_keys, rng.dirichlet(DIRICHLET_CONCENTRATION * np.array(list(W_S.values())))))
        wc = dict(zip(c_keys, rng.dirichlet(DIRICHLET_CONCENTRATION * np.array(list(W_C.values())))))
        e2, s2, c2 = hvi_components(grid, pred, ws, wc)
        h = hvi_from(e2, s2, c2, wd)
        c_k = quintiles(h)
        rhos.append(spearmanr(ref, h)[0])
        changed.append(np.mean(c_k != cls) * 100)
        kept.append(np.mean(c_k[cls == 4] == 4) * 100)
    out["sens_rho_median"] = float(np.median(rhos))
    out["sens_rho_p05"] = float(np.percentile(rhos, 5))
    out["sens_class_change_median"] = float(np.median(changed))
    out["sens_top_kept_median"] = float(np.median(kept))
    eq_s = {k: 1 / len(W_S) for k in W_S}
    eq_c = {k: 1 / len(W_C) for k in W_C}
    out["sens_equal_rho"] = float(spearmanr(ref, hvi_from(*hvi_components(grid, pred, eq_s, eq_c)))[0])
    out["sens_obs_rho"] = float(spearmanr(ref, hvi_from(*hvi_components(grid, grid["LST"].to_numpy())))[0])
    out["dist"] = {"lst_min": float(grid["LST"].min()), "lst_max": float(grid["LST"].max()),
                   "lst_mean": float(grid["LST"].mean()), "lst_sd": float(grid["LST"].std()),
                   "ndvi_mean": float(grid["NDVI"].mean()), "ndvi_sd": float(grid["NDVI"].std()),
                   "ndbi_mean": float(grid["NDBI"].mean())}
    return out


# ----------------------------------------------------------------------------- figures
def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.unicode_minus": True,
                         "pdf.fonttype": 42})
    return plt


CM = 1 / 2.54  # figures drawn at printed width (16 cm text width)


def fig_performance(df, pooled, summary, outdir):
    plt = setup_mpl()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16 * CM, 7 * CM))
    y = df["LST"].to_numpy()
    a1.scatter(y, pooled, s=3, alpha=0.4, color="#2b6cb0", linewidths=0, label="Held-out pixels")
    lo, hi = np.floor(min(y.min(), pooled.min())), np.ceil(max(y.max(), pooled.max()))
    a1.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="1:1 line")
    k, c = np.polyfit(y, pooled, 1)
    a1.plot([lo, hi], [k * lo + c, k * hi + c], color="#c53030", lw=1, label="Least-squares fit")
    a1.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Observed LST (°C)", ylabel="Predicted LST (°C)")
    m = summary["rf_pooled"]
    a1.text(0.04, 0.96, f"Pooled over the held-out blocks (n = {len(y)})\n"
            f"$R^2$ = {m['r2']:.3f}\nRMSE = {m['rmse']:.2f} °C\nMAE = {m['mae']:.2f} °C",
            transform=a1.transAxes, va="top")
    a1.legend(loc="lower right", frameon=False)
    a1.set_title("(a)", loc="left")
    res = pooled - y
    lim = np.nanpercentile(np.abs(res), 98)
    sc = a2.scatter(df["x"], df["y"], c=res, cmap="RdBu_r", vmin=-lim, vmax=lim, s=2, linewidths=0)
    a2.set_aspect("equal")
    a2.set_xticks([]), a2.set_yticks([])
    cb = fig.colorbar(sc, ax=a2, shrink=0.8)
    cb.set_label("Residual, predicted − observed (°C)")
    a2.set_title("(b)", loc="left")
    fig.tight_layout()
    fig.savefig(outdir / "fig_performance.pdf")
    plt.close(fig)


def fig_pdp(curves, df, outdir):
    plt = setup_mpl()
    fig, axes = plt.subplots(2, 3, figsize=(16 * CM, 9 * CM), sharey=True)
    for ax, v, tag in zip(axes.ravel(), PDP_VARS, "abcdef"):
        g, a = curves[v]
        ax.plot(g, a, color="#1a365d", lw=1.2)
        dec = np.percentile(df[v], np.arange(10, 100, 10))
        ax.plot(dec, np.full_like(dec, ax.get_ylim()[0]), "|", color="0.4", ms=6)
        ax.set_xlabel(PDP_LABELS[v])
        ax.set_title(f"({tag})", loc="left")
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted LST (°C)")
    fig.tight_layout()
    fig.savefig(outdir / "fig_partial_dependence.pdf")
    plt.close(fig)


def fig_components(hvi, outdir):
    plt = setup_mpl()
    names = ["Very Low", "Low", "Moderate", "High", "Very High"]
    E = [hvi["classes"][c]["E"] for c in CLASS_NAMES]
    S = [hvi["classes"][c]["S"] for c in CLASS_NAMES]
    nC = [1 - hvi["classes"][c]["C"] for c in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(10 * CM, 7 * CM))
    x = np.arange(5)
    w = 0.26
    ax.bar(x - w, E, w, label="Exposure $E$", color="#2b6cb0")
    ax.bar(x, S, w, label="Sensitivity $S$", color="#38a169")
    ax.bar(x + w, nC, w, label="Lack of adaptive capacity $1-C$", color="#c53030")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Mean component value (0–1)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(outdir / "fig_hvi_components.pdf")
    plt.close(fig)


# ----------------------------------------------------------------------------- macros
def fmt_int(v):
    v = int(round(v))
    return f"{v:,}".replace(",", "{,}") if v >= 10000 else str(v)


def fmt_r(v):
    return f"${'+' if v >= 0 else '-'}{abs(v):.2f}$"


def fmt_dec(v, nd=2):
    """Plain decimal with a true minus sign; avoids '-0.00'."""
    s = f"{v:.{nd}f}"
    if float(s) == 0:
        return f"{0:.{nd}f}"
    return s.replace("-", "$-$")


def macros(res):
    m = {}
    cv = res["cv"]
    for key, pre in (("rf", "rf"), ("rfnm", "rfnm"), ("ols", "ols"), ("lin", "lin")):
        m[pre + "Rsq"] = fmt_dec(cv[key]["r2"]["mean"], 3)
        m[pre + "Rmse"] = f"{cv[key]['rmse']['mean']:.2f}"
        m[pre + "Mae"] = f"{cv[key]['mae']['mean']:.2f}"
    m["rfRsqShort"] = f"{cv['rf']['r2']['mean']:.2f}"
    m["rfRsqSD"] = f"{cv['rf']['r2']['sd']:.3f}"
    m["rfRmseSD"] = f"{cv['rf']['rmse']['sd']:.2f}"
    m["rfMaeSD"] = f"{cv['rf']['mae']['sd']:.2f}"
    m["morphGainRmse"] = f"{-cv['morph_gain_rmse']:+.2f}".replace("-", "$-$").replace("+", "$+$")
    m["morphBlocksBetter"] = str(cv["morph_blocks_better"])
    names = {"NDVI": "NDVI", "NDBI": "NDBI", "HW": "HW", "ISA": "ISA", "ELEV": "Elev", "SVF": "SVF",
             "DIST": "Dist", "SLOPE": "Slope", "ALBEDO": "Alb"}
    for v, n in names.items():
        m["imp" + n] = f"{res['impurity'][v]:.3f}"
        m["pimp" + n] = fmt_dec(res["permutation"][v])
        m["cor" + n] = fmt_r(res["pearson"][v])
    m["pimpVegGroup"] = fmt_dec(res["permutation"]["VegGroup"])
    m["pimpMorphGroup"] = fmt_dec(res["permutation"]["MorphGroup"])
    p = res["pdp"]
    m["pdpNdviSlope"] = f"{p['ndvi_slope_per_0p1']:.1f}"
    m["pdpElevLapse"] = f"{p['elev_lapse_per_km']:.0f}"
    if "hw_rise_0p2_to_1p5" in p:
        m["pdpHwRise"] = f"{p['hw_rise_0p2_to_1p5']:.1f}"
    # curve shapes: pdp<Var>Change (degC, signed, 5th to 95th percentile), pdp<Var>Steep (predictor value
    # where the curve is steepest), pdp<Var>Ninety (value by which 90% of the change is reached)
    short = {"NDVI": "Ndvi", "NDBI": "Ndbi", "HW": "Hw", "SVF": "Svf", "ELEV": "Elev", "ALBEDO": "Alb"}
    for v, s in p.get("shape", {}).items():
        n = short.get(v, v.title())
        xf = (lambda x: f"{int(round(x, -1)):,}".replace(",", "{,}")) if v == "ELEV" else (lambda x: fmt_dec(x, 2))
        m[f"pdp{n}Change"] = fmt_dec(abs(s["change"]), 1)
        m[f"pdp{n}Steep"] = xf(s["x_steep"])
        m[f"pdp{n}Ninety"] = xf(s["x_90"])
        m[f"pdp{n}Lo"] = xf(s["x_lo"])
        m[f"pdp{n}Hi"] = xf(s["x_hi"])
    m["nSample"] = str(res["n_sample"])
    f = res["final_model"]
    words = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
    m["maxDepth"] = str(f["max_depth"])
    m["minLeaf"] = str(f["min_samples_leaf"])
    m["maxFeat"] = "all nine" if f["n_split"] == len(PREDICTORS) else words.get(f["n_split"], str(f["n_split"]))
    m["nTrees"] = str(res["settings"]["n_trees"])
    m["nGrid"] = str(res["settings"]["grid_size"])
    m["seed"] = str(res["settings"]["seed"])
    v = res["versions"]
    m["pyVersion"], m["sklearnVersion"], m["mplVersion"] = v["python"], v["scikit-learn"], v["matplotlib"]
    if "hvi" in res:
        h = res["hvi"]
        for c in CLASS_NAMES:
            d = h["classes"][c]
            m[f"hvi{c}lst"] = f"{d['lst']:.1f}"
            m[f"hvi{c}min"] = f"{d['min']:.1f}"
            m[f"hvi{c}max"] = f"{d['max']:.1f}"
            m[f"hvi{c}ndvi"] = f"{d['ndvi']:.3f}"
            m[f"hvi{c}hw"] = f"{d['hw']:.2f}"
            m[f"hvi{c}pop"] = fmt_int(d["pop"])
        m["compVLe"] = f"{h['classes']['VL']['E']:.2f}"
        m["compVLs"] = f"{h['classes']['VL']['S']:.2f}"
        m["compVLc"] = f"{h['classes']['VL']['C']:.2f}"
        m["compVHe"] = f"{h['classes']['VH']['E']:.2f}"
        m["compVHs"] = f"{h['classes']['VH']['S']:.2f}"
        m["compVHc"] = f"{h['classes']['VH']['C']:.2f}"
        m["popShareTopTwo"] = f"{h['pop_share_top_two']:.0f}"
        m["popShareVH"] = f"{h['pop_share_vh']:.0f}"
        m["lstGapClasses"] = f"{h['lst_gap_classes']:.1f}"
        m["sensRhoMedian"] = f"{h['sens_rho_median']:.2f}"
        m["sensRhoLow"] = f"{h['sens_rho_p05']:.2f}"
        m["sensClassChange"] = f"{h['sens_class_change_median']:.0f}\\%"
        m["sensTopKept"] = f"{h['sens_top_kept_median']:.0f}\\%"
        m["sensEqualRho"] = f"{h['sens_equal_rho']:.2f}"
        m["sensObsRho"] = f"{h['sens_obs_rho']:.2f}"
        dd = h["dist"]
        m.update({"lstMin": f"{dd['lst_min']:.1f}", "lstMax": f"{dd['lst_max']:.1f}",
                  "lstMean": f"{dd['lst_mean']:.1f}", "lstSD": f"{dd['lst_sd']:.1f}",
                  "ndviMean": f"{dd['ndvi_mean']:.3f}", "ndviSD": f"{dd['ndvi_sd']:.3f}",
                  "ndbiMean": f"{dd['ndbi_mean']:.3f}"})
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sample", required=True)
    ap.add_argument("--grid")
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--quick", action="store_true",
                    help="100 trees, 2 grid points and 50 weight sets: a test of the pipeline, not for the paper")
    ap.add_argument("--pdp-only", action="store_true",
                    help="recompute only the partial dependence of the stored final model")
    args = ap.parse_args()
    root = Path(args.root)

    df = pd.read_csv(args.sample)
    missing = [c for c in ["x", "y", "LST"] + PREDICTORS if c not in df.columns]
    if missing:
        raise SystemExit(f"sample.csv lacks columns: {missing}")
    df = df.dropna(subset=["LST"] + PREDICTORS).reset_index(drop=True)
    if args.pdp_only:
        pdp_only(df, args, root / "results" / "revision_results.json")
        return
    blocks_made = "block" not in df.columns
    if blocks_made:
        df["block"] = KMeans(5, n_init=10, random_state=SEED).fit_predict(df[["x", "y"]]) + 1
        print("No 'block' column: five blocks made by k-means on (x, y), seed 42, as stated in Section 2.4.")

    import platform
    import matplotlib
    import sklearn
    grid_size = len(QUICK_GRID if args.quick else GRID)
    print(f"Nested spatial cross-validation ({grid_size} combinations tuned inside the training blocks; "
          f"this is the long step) ...")
    summary, per_block, pooled, perm = cross_validate(df, args)
    print("Final model (tuned on all five blocks), importance and partial dependence ...")
    rf, impurity, final = fit_full(df, args)
    pdp, curves = pdp_summary(rf, df)
    res = {"n_sample": int(len(df)), "blocks_made_by_kmeans": blocks_made,
           "settings": {"n_trees": 100 if args.quick else N_TREES, "grid_size": grid_size,
                        "grid": QUICK_GRID if args.quick else GRID, "seed": SEED, "quick": args.quick},
           "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                        "matplotlib": matplotlib.__version__, "numpy": np.__version__,
                        "pandas": pd.__version__},
           "final_model": final,
           "cv": summary, "cv_per_block": per_block, "impurity": impurity, "permutation": perm,
           "pearson": {v: float(pearsonr(df[v], df["LST"])[0]) for v in PREDICTORS}, "pdp": pdp}
    if args.grid:
        print("HVI and weight sensitivity ...")
        grid = pd.read_csv(args.grid)
        need = ["LST", "POPDENS", "SOCVULN"] + PREDICTORS
        lacking = [c for c in need if c not in grid.columns]
        if lacking:
            raise SystemExit(f"grid.csv lacks columns: {lacking}")
        grid = grid.dropna(subset=need).reset_index(drop=True)
        res["hvi"] = hvi_analysis(grid, rf, args)

    (root / "results").mkdir(exist_ok=True)
    if "hvi" in res:
        res["hvi"].pop("_map").round(4).to_csv(root / "results" / "hvi_grid.csv", index=False)
    (root / "results" / "revision_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    gen = root / "paper" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by analysis/revision_analyses.py from results/revision_results.json. Do not edit."]
    if args.quick:
        lines.append("% WARNING: --quick run (100 trees, 2 grid points, 50 weight sets): not for the paper.")
    lines += [f"\\renewcommand{{\\{k}}}{{{v}}}" for k, v in macros(res).items()]
    (gen / "numbers_data.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    figdir = root / "paper" / "figures" / "generated"
    figdir.mkdir(parents=True, exist_ok=True)
    fig_performance(df, pooled, summary, figdir)
    fig_pdp(curves, df, figdir)
    if "hvi" in res:
        fig_components(res["hvi"], figdir)
    print(f"Done. {len(macros(res))} macros written to {gen / 'numbers_data.tex'}")


if __name__ == "__main__":
    main()

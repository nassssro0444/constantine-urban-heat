"""Figures 1, 2, 4 and 5 of the article, drawn to be read both in color and in black and white print.

Same data as p07_maps.py and revision_analyses.py; only the drawing changes:
  * the figures are drawn at the journal's text width (15 cm), so the text is printed at the size set here;
  * every map uses a color scale whose lightness changes in one direction only, so high and low values stay
    distinct in gray (with a blue-white-red scale, the hottest and the coolest places print as the same gray);
  * the outline of the old city is drawn around it, 210 m outside its limit, so that the line does not hide it;
  * the commune boundary and the limits of the five spatial blocks are added to the map of residuals;
  * a small outline of Algeria shows where Constantine lies (only this outline is drawn, without neighboring borders).

Figure 1  (a) relief (NASADEM), (b) mean summer land surface temperature, 2015-2025
Figure 2  (a) NDVI, (b) NDBI, (c) height-to-width ratio, (d) sky view factor
Figure 4  (a) predicted against observed temperature on the held-out blocks, (b) map of the residuals
Figure 5  partial dependence curves
(Figure 3 is the workflow diagram, which holds no data.)

Figure 4 needs the prediction of each sampled pixel by the model trained without its block. They are computed
again from data/sample.csv with the hyperparameters stored in results/revision_results.json, and the script stops
unless every per-block and pooled score equals the stored one.

usage (from the project folder):  python analysis/figures_print.py [--out paper/figures/print] [--n-jobs 4]
Writes fig1_study_area, fig2_predictors, fig4_performance and fig5_partial_dependence as PNG (for the text) and TIFF
(separate files for the journal), and results/heldout_predictions.csv.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import LightSource, LinearSegmentedColormap
from matplotlib.font_manager import fontManager
from matplotlib.lines import Line2D
from PIL import Image
from pyproj import Transformer
from rasterio.features import geometry_mask
from shapely.geometry import MultiPoint, shape
from shapely.ops import unary_union, voronoi_diagram
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "analysis"), str(ROOT / "analysis" / "pipeline")]
import revision_analyses as ra                                                   # noqa: E402
from common import INTERIM, RES, commune_mask, grid, read_tif                    # noqa: E402
from p07_maps import draw_geom, overlays                                         # noqa: E402

CM = 1 / 2.54
WIDTH = 15.0 * CM                     # text width of the journal: A4 with 3 cm margins
DPI_MAP, DPI_LINE = 400, 600
FONTS = [f for f in ("Arial", "Liberation Sans") if f in {x.name for x in fontManager.ttflist}] + ["DejaVu Sans"]
HALO = [pe.withStroke(linewidth=2.2, foreground="white")]
RING = 210                            # distance (m) between the old city and the line drawn around it
NATURAL_EARTH = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
                 "ne_50m_admin_0_countries.geojson")                                 # public domain, 1:50 million
plt.rcParams.update({"font.family": FONTS, "font.size": 8,
                     "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.unicode_minus": True})
# residuals: dark blue (model too cool) - gray - yellow (model too warm); lightness only increases
RESID = LinearSegmentedColormap.from_list("resid", ["#0b1f5c", "#3c5a9a", "#8f97a3", "#d9b44a", "#ffe45c"])


def add_axes_cm(fig, left, bottom, width, height):
    w, h = fig.get_size_inches() / CM
    return fig.add_axes([left / w, bottom / h, width / w, height / h])


def frame(ax, geo, extent, xlabel=True, ylabel=True, scalebar=True, rivers_kw=None):
    commune, rivers, old, peak = geo
    for r in rivers:
        draw_geom(ax, r.intersection(commune.buffer(2000)), **(rivers_kw or dict(color="#1f5fbf", lw=0.7)))
    draw_geom(ax, commune, color="black", lw=0.9)
    ring = old.buffer(RING)
    draw_geom(ax, ring, color="white", lw=2.6, solid_joinstyle="round")
    draw_geom(ax, ring, color="black", lw=1.3, solid_joinstyle="round")
    ax.plot(peak.x / 1e3, peak.y / 1e3, marker="^", color="black", ms=4.5, mfc="white", mew=0.9, zorder=5)
    ax.set_xlim(*extent[:2]); ax.set_ylim(*extent[2:]); ax.set_aspect("equal")
    ax.set_xticks([280, 285, 290, 295, 300]); ax.set_yticks([4015, 4020, 4025, 4030, 4035])
    if xlabel:
        ax.set_xlabel("Easting (km)")
    else:
        ax.tick_params(labelbottom=False)
    if ylabel:
        ax.set_ylabel("Northing (km)")
    else:
        ax.tick_params(labelleft=False)
    x0 = extent[0] + 0.04 * (extent[1] - extent[0]); y0 = extent[2] + 0.05 * (extent[3] - extent[2])
    if scalebar:
        ax.plot([x0, x0 + 5], [y0, y0], color="black", lw=2.2, solid_capstyle="butt")
        ax.text(x0 + 2.5, y0 + 0.45, "5 km", ha="center", va="bottom", fontsize=7, path_effects=HALO)
    # north arrow: the letter below, the arrow above it
    xa = extent[0] + 0.07 * (extent[1] - extent[0]); yt = extent[3] - 0.035 * (extent[3] - extent[2])
    ax.annotate("", xy=(xa, yt), xytext=(xa, yt - 2.3),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0, mutation_scale=9))
    ax.text(xa, yt - 2.5, "N", ha="center", va="top", fontsize=8, fontweight="bold", path_effects=HALO)


def label_old_city(ax, old, dx=-1.7, dy=6.6):
    c = old.centroid
    ax.annotate("Old city", xy=(c.x / 1e3, c.y / 1e3), xytext=(c.x / 1e3 + dx, c.y / 1e3 + dy), fontsize=7,
                ha="center", va="center", path_effects=HALO,
                arrowprops=dict(arrowstyle="-", color="black", lw=0.6, shrinkA=1, shrinkB=8))


def algeria():
    """Outline of Algeria from Natural Earth, kept in data/interim/algeria_outline.geojson."""
    f = INTERIM / "algeria_outline.geojson"
    if not f.exists():
        raw = ROOT / "data" / "raw" / "naturalearth" / "ne_50m_admin_0_countries.geojson"
        if not raw.exists():
            raw.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(NATURAL_EARTH, raw)
        one = next(x for x in json.loads(raw.read_text(encoding="utf-8"))["features"] if x["properties"].get("ADM0_A3") == "DZA")
        f.write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"name": "Algeria", "source": "Natural Earth, 1:50 million"},
             "geometry": one["geometry"]}]}), encoding="utf-8")
    return shape(json.loads(f.read_text(encoding="utf-8"))["features"][0]["geometry"])


def locator(ax, old):
    """Small map in the lower right corner of the panel: Algeria and the position of Constantine."""
    land, c = algeria(), old.centroid
    lon, lat = Transformer.from_crs("EPSG:32632", "EPSG:4326", always_xy=True).transform(c.x, c.y)
    a = ax.inset_axes([0.735, 0.02, 0.25, 0.30], zorder=6)
    for p in getattr(land, "geoms", [land]):
        a.fill(*p.exterior.xy, facecolor="0.88", edgecolor="black", lw=0.6)
    a.plot(lon, lat, "o", color="black", ms=2.8)
    a.text(2.6, 27.5, "Algeria", ha="center", va="center", fontsize=6.3)
    a.set(xlim=(-9.6, 13.0), ylim=(18.0, 38.2), xticks=[], yticks=[], facecolor="white")
    a.set_aspect(1 / np.cos(np.radians(28)))


def handles():
    return [Line2D([], [], color="black", lw=0.9, label="Commune boundary"),
            Line2D([], [], color="black", lw=1.3, path_effects=[pe.withStroke(linewidth=2.6, foreground="white")],
                   label="Old city"),
            Line2D([], [], color="#1f5fbf", lw=0.7, label="Rivers"),
            Line2D([], [], color="black", marker="^", mfc="white", ms=4.5, ls="", label="Djebel El Ouahch")]


def save(fig, out, name, dpi, tiff_dpi=None):
    fig.savefig(out / f"{name}.png", dpi=dpi, facecolor="white")
    plt.close(fig)
    im = Image.open(out / f"{name}.png").convert("RGB")
    d = tiff_dpi or dpi
    if d != dpi:
        im = im.resize((round(im.width * d / dpi), round(im.height * d / dpi)), Image.LANCZOS)
    im.save(out / f"{name}.tif", dpi=(d, d), compression="tiff_lzw")
    print(f"{name}: {im.width}x{im.height} px at {d} dpi")


def map_extent(geo):
    b, peak = geo[0].bounds, geo[3]
    return [min(b[0], peak.x) / 1e3 - 1, max(b[2], peak.x) / 1e3 + 1,
            min(b[1], peak.y) / 1e3 - 1, max(b[3], peak.y) / 1e3 + 1]


def figure1(out, geo):
    tr, w, h = grid()
    extent = map_extent(geo)
    gd = pd.read_csv(ROOT / "data" / "grid.csv", usecols=["x", "y", "LST"])
    lst = np.full((h, w), np.nan)
    c = ((gd["x"] - tr.c) // RES).astype(int).to_numpy(); r = ((tr.f - gd["y"]) // RES).astype(int).to_numpy()
    lst[r, c] = gd["LST"].to_numpy()
    pw = 6.48                                                        # panel width (cm); height follows the map frame
    ph = pw * (extent[3] - extent[2]) / (extent[1] - extent[0])
    key = 0.55                                                       # strip for the key at the foot of the figure (cm)
    fig = plt.figure(figsize=(WIDTH, (key + 2.75 + ph + 0.60) * CM))
    ax, ax2 = (add_axes_cm(fig, x, key + 2.75, pw, ph) for x in (1.42, 8.34))
    cax, cax2 = (add_axes_cm(fig, x, key + 1.05, pw - 1.0, 0.26) for x in (1.92, 8.84))
    # (a) relief: hillshade over the whole frame, elevation tint inside the commune, contours every 200 m
    with rasterio.open(INTERIM / "relief_frame.tif") as src:
        rel, rtr = src.read(1).astype(float), src.transform
    rh, rw = rel.shape
    ext = [rtr.c / 1e3, (rtr.c + rw * RES) / 1e3, (rtr.f - rh * RES) / 1e3, rtr.f / 1e3]
    hs = LightSource(azdeg=315, altdeg=45).hillshade(np.nan_to_num(rel, nan=np.nanmean(rel)), vert_exag=2,
                                                     dx=RES, dy=RES)
    inside = ~geometry_mask([geo[0].__geo_interface__], out_shape=rel.shape, transform=rtr)
    em = np.where(inside, rel, np.nan)
    ax.imshow(0.45 + 0.55 * hs, extent=ext, cmap="gray", vmin=0, vmax=1)
    im = ax.imshow(em, extent=ext, cmap="YlOrBr", alpha=0.62, vmin=np.nanpercentile(em, 1),
                   vmax=np.nanpercentile(em, 99))
    from scipy.ndimage import gaussian_filter
    sm = np.where(inside, gaussian_filter(rel, 4), np.nan)
    xs = (rtr.c + (np.arange(rw) + 0.5) * RES) / 1e3; ys = (rtr.f - (np.arange(rh) + 0.5) * RES) / 1e3
    cs = ax.contour(xs, ys, sm, levels=[400, 600, 800, 1000], colors="0.15", linewidths=0.45)
    cl = ax.clabel(cs, fmt="%d", fontsize=5.8, inline=True, inline_spacing=2)
    plt.setp(cl, path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    fig.colorbar(im, cax=cax, extend="both", orientation="horizontal").set_label("Elevation (m)")
    ax.set_title("(a) Relief", loc="left")
    frame(ax, geo, extent)
    label_old_city(ax, geo[2])
    locator(ax, geo[2])
    # (b) mean summer LST: light = cooler, dark = warmer; a mark on the scale shows the mean of the commune
    lo, hi, mu = np.nanpercentile(lst, 2), np.nanpercentile(lst, 98), float(gd["LST"].mean())
    e2 = [tr.c / 1e3, (tr.c + w * RES) / 1e3, (tr.f - h * RES) / 1e3, tr.f / 1e3]
    im2 = ax2.imshow(lst, extent=e2, cmap="YlOrRd", vmin=lo, vmax=hi, interpolation="nearest")
    cb = fig.colorbar(im2, cax=cax2, extend="both", orientation="horizontal")
    cb.set_label("Mean summer LST (°C)")
    cb.ax.axvline(mu, color="black", lw=1.3)
    cb.ax.text(mu, 1.15, f"mean {mu:.1f}", transform=cb.ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=6.5)
    ax2.set_title("(b) Mean summer LST, 2015–2025", loc="left")
    frame(ax2, geo, extent, ylabel=False, rivers_kw=dict(color="#1f5fbf", lw=0.6))
    label_old_city(ax2, geo[2])
    fig.legend(handles=handles(), loc="lower center", bbox_to_anchor=(0.527, 0.0), ncol=4, frameon=False,
               handlelength=2.0, columnspacing=2.2, borderaxespad=0.1)
    save(fig, out, "fig1_study_area", DPI_MAP)
    return mu


def figure2(out, geo):
    tr, w, h = grid(); m = commune_mask(); extent = map_extent(geo)
    layers = [("ndvi_mean", "YlGn", "(a) NDVI", None), ("ndbi_mean", "YlOrBr", "(b) NDBI", None),
              ("hw", "magma_r", "(c) Height-to-width ratio (H/W)", 0.0), ("svf", "cividis", "(d) Sky view factor (SVF)", None)]
    e2 = [tr.c / 1e3, (tr.c + w * RES) / 1e3, (tr.f - h * RES) / 1e3, tr.f / 1e3]
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 12.8 * CM), sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.03, wspace=0.02, hspace=0.02)
    for k, (ax, (name, cmap, title, lo0)) in enumerate(zip(axs.ravel(), layers)):
        a = np.where(m, read_tif(INTERIM / f"{name}.tif"), np.nan)
        lo, hi = np.nanpercentile(a, 2), np.nanpercentile(a, 98)
        im = ax.imshow(a, extent=e2, cmap=cmap, vmin=lo if lo0 is None else lo0, vmax=hi, interpolation="nearest")
        cb = fig.colorbar(im, ax=ax, shrink=0.80, pad=0.015, aspect=22, extend="max" if name == "hw" else "both")
        cb.ax.tick_params(labelsize=6.8)
        ax.set_title(title, loc="left")
        frame(ax, geo, extent, xlabel=k >= 2, ylabel=k % 2 == 0)
    fig.legend(handles=handles(), loc="outside lower center", ncol=4, frameon=False, handlelength=2.0, columnspacing=2.2)
    save(fig, out, "fig2_predictors", DPI_MAP)


def heldout(n_jobs):
    """Predictions of the nine-predictor Random Forest on the held-out blocks, checked against the stored scores."""
    res = json.loads((ROOT / "results" / "revision_results.json").read_text(encoding="utf-8"))
    df = pd.read_csv(ROOT / "data" / "sample.csv").dropna(subset=["LST"] + ra.PREDICTORS).reset_index(drop=True)
    if "block" not in df.columns:
        df["block"] = KMeans(5, n_init=10, random_state=ra.SEED).fit_predict(df[["x", "y"]]) + 1
    args = argparse.Namespace(quick=False, n_jobs=n_jobs)
    pooled = np.full(len(df), np.nan)
    for row in res["cv_per_block"]["rf"]:
        tr, te = df["block"] != row["block"], df["block"] == row["block"]
        model = ra.make_rf(args, row["params"], len(ra.PREDICTORS)).fit(df.loc[tr, ra.PREDICTORS], df.loc[tr, "LST"])
        pooled[te.to_numpy()] = model.predict(df.loc[te, ra.PREDICTORS])
        got = ra.metrics(df.loc[te, "LST"], pooled[te.to_numpy()])
        for k in ("r2", "rmse", "mae"):
            if abs(got[k] - row[k]) > 1e-9:
                raise SystemExit(f"block {row['block']}: {k} = {got[k]} but the stored result is {row[k]}")
    got, want = ra.metrics(df["LST"], pooled), res["cv"]["rf_pooled"]
    if any(abs(got[k] - want[k]) > 1e-9 for k in want):
        raise SystemExit(f"pooled scores {got} differ from the stored {want}")
    print("held-out predictions equal the stored scores:", {k: round(v, 4) for k, v in got.items()})
    df.assign(LST_pred=pooled)[["x", "y", "block", "LST", "LST_pred"]].round(3).to_csv(
        ROOT / "results" / "heldout_predictions.csv", index=False)
    return df, pooled, res


def block_limits(df, commune):
    """Limits between the spatial blocks: k-means gives each pixel to the nearest block center, so they are the lines
    of equal distance between the centers (checked on the pixels)."""
    cen = df.groupby("block")[["x", "y"]].mean()
    d = np.hypot(df["x"].to_numpy()[:, None] - cen["x"].to_numpy(), df["y"].to_numpy()[:, None] - cen["y"].to_numpy())
    wrong = int((cen.index.to_numpy()[d.argmin(axis=1)] != df["block"].to_numpy()).sum())
    if wrong > 0.002 * len(df):
        raise SystemExit(f"{wrong} pixels lie on the other side of the block limits")
    print(f"limits of the {len(cen)} blocks: {wrong} of {len(df)} pixels on the other side; block sizes",
          df["block"].value_counts().sort_index().tolist())
    cells = voronoi_diagram(MultiPoint(cen.to_numpy()), envelope=commune.buffer(5000))
    return unary_union([c.boundary for c in cells.geoms]).intersection(commune)


def figure4(out, geo, df, pooled, res):
    y, rsd = df["LST"].to_numpy(), pooled - df["LST"].to_numpy()
    fig = plt.figure(figsize=(WIDTH, 7.45 * CM))
    a1, a2 = add_axes_cm(fig, 1.05, 1.05, 5.85, 5.85), add_axes_cm(fig, 7.25, 1.05, 6.10, 5.85)
    cax = add_axes_cm(fig, 13.52, 1.35, 0.24, 5.25)
    a1.scatter(y, pooled, s=2.5, alpha=0.35, color="#5b84b1", linewidths=0, rasterized=True)
    lo, hi = np.floor(min(y.min(), pooled.min())), np.ceil(max(y.max(), pooled.max()))
    a1.plot([lo, hi], [lo, hi], color="black", ls=(0, (5, 3)), lw=0.9, label="1:1 line")
    k, c = np.polyfit(y, pooled, 1)
    a1.plot([lo, hi], [k * lo + c, k * hi + c], color="#a50f15", lw=1.6, label="Least-squares fit")
    a1.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Observed LST (°C)", ylabel="Predicted LST (°C)")
    a1.set_xticks(range(35, 54, 5)); a1.set_yticks(range(35, 54, 5))
    p = res["cv"]["rf_pooled"]
    a1.text(0.04, 0.965, f"All {len(y)} pixels pooled\n$R^2$ = {p['r2']:.3f}\nRMSE = {p['rmse']:.2f} °C\n"
            f"MAE = {p['mae']:.2f} °C", transform=a1.transAxes, va="top", fontsize=7.2)
    a1.legend(loc="lower right", frameon=False)
    a1.set_title("(a)", loc="left")
    lim = np.nanpercentile(np.abs(rsd), 98)
    draw_geom(a2, geo[0], color="black", lw=0.8)
    sc = a2.scatter(df["x"] / 1e3, df["y"] / 1e3, c=rsd, cmap=RESID, vmin=-lim, vmax=lim, s=2.4, linewidths=0,
                    rasterized=True)
    lines = block_limits(df, geo[0])
    draw_geom(a2, lines, color="white", lw=2.0, zorder=3)
    draw_geom(a2, lines, color="black", lw=0.8, zorder=4)
    b = geo[0].bounds
    dx, dy = (b[2] - b[0]) / 1e3, (b[3] - b[1]) / 1e3                # equal scale on both axes, map centered
    km = max(dx / 6.10, dy / 5.85) * 1.06                           # km per cm of the panel
    mx, my = (b[0] + b[2]) / 2e3, (b[1] + b[3]) / 2e3
    a2.set(xlim=(mx - km * 3.05, mx + km * 3.05), ylim=(my - km * 2.925, my + km * 2.925))
    a2.set_xticks([]); a2.set_yticks([])
    x0, y0 = b[0] / 1e3, b[1] / 1e3 + 0.3
    a2.plot([x0, x0 + 5], [y0, y0], color="black", lw=2.2, solid_capstyle="butt")
    a2.text(x0 + 2.5, y0 + 0.4, "5 km", ha="center", va="bottom", fontsize=7)
    cb = fig.colorbar(sc, cax=cax, extend="both")
    cb.set_label("Residual: predicted − observed (°C)")
    a2.set_title("(b)", loc="left")
    save(fig, out, "fig4_performance", DPI_LINE)


def figure5(out, df, res):
    labels = {"NDVI": "NDVI", "NDBI": "NDBI", "HW": "Height-to-width ratio (H/W)", "SVF": "Sky view factor (SVF)",
              "ELEV": "Elevation (m)", "ALBEDO": "Albedo"}
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 8.8 * CM), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03)
    for ax, v, tag in zip(axes.ravel(), ra.PDP_VARS, "abcdef"):
        cur = res["pdp"]["curves"][v]
        ax.plot(cur["x"], cur["pdp"], color="#1a365d", lw=1.3)
        dec = np.percentile(df[v], np.arange(10, 100, 10))
        dec = dec[(dec >= cur["x"][0]) & (dec <= cur["x"][-1])]
        ax.plot(dec, np.full_like(dec, 0.035), "|", color="0.25", ms=5, mew=0.8, transform=ax.get_xaxis_transform())
        ax.set_xlabel(labels[v]); ax.set_title(f"({tag})", loc="left")
    axes[0, 0].set_ylim(43.4, 47.0)
    axes[0, 0].set_yticks([44, 45, 46, 47])
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted LST (°C)")
    save(fig, out, "fig5_partial_dependence", DPI_LINE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "paper" / "figures" / "print"))
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--only", help="draw only these figures, for example 15 for Figures 1 and 5")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    geo = overlays()
    todo = a.only or "1245"
    if "1" in todo:
        figure1(out, geo)
    if "2" in todo:
        figure2(out, geo)
    if "4" in todo or "5" in todo:
        df, pooled, res = heldout(a.n_jobs)
    if "4" in todo:
        figure4(out, geo, df, pooled, res)
    if "5" in todo:
        figure5(out, df, res)


if __name__ == "__main__":
    main()

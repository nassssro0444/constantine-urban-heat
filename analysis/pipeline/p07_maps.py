"""Step 7. Figures 1 and 2 (maps), drawn from the pipeline rasters.

Figure 1: (a) relief (NASADEM) with rivers, the old city and Djebel El Ouahch; (b) mean summer LST (2015-2025),
          colours centred on the commune mean. No location map of Algeria: Elsevier's policy on jurisdictional
          claims asks that maps show only the area studied (Urban Climate Guide for Authors, December 2026).
Figure 2: (a) NDVI, (b) NDBI, (c) H/W, (d) sky view factor, each with the commune boundary, the old city and rivers.
All panels: WGS 84 / UTM zone 32N, coordinates in km, one boundary (the commune of OpenStreetMap).
Rasters are embedded at 300 dpi (Elsevier's minimum for images) and fonts as TrueType.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.colors import LightSource, TwoSlopeNorm
from pyproj import Transformer
from shapely.ops import transform as shp_transform

from common import CRS, INTERIM, RES, ROOT, commune_mask, grid, read_tif

FIGDIR = ROOT / "paper" / "figures" / "generated"
DPI = 300  # resolution of the rasters inside the PDF figures (Elsevier: at least 300 dpi)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})


def lines_utm(name):
    to_utm = Transformer.from_crs("EPSG:4326", CRS, always_xy=True).transform
    feats = json.loads((INTERIM / f"osm_{name}.geojson").read_text(encoding="utf-8"))["features"]
    return feats, to_utm


def overlays():
    commune = shapely.geometry.shape(json.loads((INTERIM / "commune_utm.geojson").read_text(encoding="utf-8"))
                                     ["features"][0]["geometry"])
    feats, to_utm = lines_utm("rivers")
    rivers = [shp_transform(to_utm, shapely.geometry.shape(f["geometry"])) for f in feats
              if f["properties"]["waterway"] == "river"]
    named, _ = lines_utm("named")
    old = [shp_transform(to_utm, shapely.geometry.shape(f["geometry"])) for f in named
           if "vieille ville" in (f["properties"]["name"] + f["properties"]["name_fr"]).lower()
           and f["geometry"]["type"] != "Point"][0]
    peak = [shp_transform(to_utm, shapely.geometry.shape(f["geometry"])) for f in named
            if f["properties"]["tags"].get("natural") == "peak"][0]
    return commune, rivers, old, peak


def draw_geom(ax, g, **kw):
    geoms = getattr(g, "geoms", [g])
    for p in geoms:
        if p.geom_type in ("Polygon",):
            x, y = p.exterior.xy
            ax.plot(np.array(x) / 1e3, np.array(y) / 1e3, **kw)
        elif p.geom_type in ("LineString",):
            x, y = p.xy
            ax.plot(np.array(x) / 1e3, np.array(y) / 1e3, **kw)
        elif p.geom_type.startswith("Multi") or p.geom_type == "GeometryCollection":
            draw_geom(ax, p, **kw)


def decorate(ax, commune, rivers, old, peak, extent, legend=False):
    for r in rivers:
        draw_geom(ax, r.intersection(commune.buffer(2000)), color="#1f5fbf", lw=0.8)
    draw_geom(ax, commune, color="black", lw=0.9)
    draw_geom(ax, old, color="#d62728", lw=1.1)
    ax.plot(peak.x / 1e3, peak.y / 1e3, marker="^", color="black", ms=5, mfc="white", mew=0.9)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[2], extent[3]); ax.set_aspect("equal")
    ax.set_xlabel("Easting (km)"); ax.set_ylabel("Northing (km)")
    x0, y0 = extent[0] + 0.04 * (extent[1] - extent[0]), extent[2] + 0.05 * (extent[3] - extent[2])
    ax.plot([x0, x0 + 5], [y0, y0], color="black", lw=2.5, solid_capstyle="butt")
    ax.text(x0 + 2.5, y0 + 0.35, "5 km", ha="center", va="bottom", fontsize=7)
    # upper-left corner: the summit of Djebel El Ouahch lies at the north-east tip of the commune
    xa, ya = extent[0] + 0.07 * (extent[1] - extent[0]), extent[3] - 0.16 * (extent[3] - extent[2])
    ax.annotate("N", xy=(xa, ya + 1.6), xytext=(xa, ya), ha="center", fontsize=8, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1))
    if legend:
        from matplotlib.lines import Line2D
        h = [Line2D([], [], color="black", lw=0.9, label="Commune boundary"),
             Line2D([], [], color="#d62728", lw=1.1, label="Old city"),
             Line2D([], [], color="#1f5fbf", lw=0.8, label="Rivers"),
             Line2D([], [], color="black", marker="^", mfc="white", ls="", label="Djebel El Ouahch")]
        ax.legend(handles=h, loc="lower right", fontsize=7, frameon=True, framealpha=0.9)


def raster_ax(ax, arr, tr, cmap, vmin, vmax, title, cbar_label, norm=None, ticks=None, ticklabels=None,
              cbar_kw=None):
    h, w = arr.shape
    ext = [tr.c / 1e3, (tr.c + w * RES) / 1e3, (tr.f - h * RES) / 1e3, tr.f / 1e3]
    im = ax.imshow(arr, extent=ext, cmap=cmap, vmin=None if norm else vmin, vmax=None if norm else vmax,
                   norm=norm, interpolation="nearest")
    ax.set_title(title, loc="left")
    cb = plt.colorbar(im, ax=ax, ticks=ticks, **(cbar_kw or dict(shrink=0.78, pad=0.02)))
    cb.set_label(cbar_label)
    if ticklabels:
        cb.ax.set_yticklabels(ticklabels)
    return ext


def main():
    FIGDIR.mkdir(parents=True, exist_ok=True)
    tr, w, h = grid()
    m = commune_mask()
    commune, rivers, old, peak = overlays()
    bx = commune.bounds
    # the summit of Djebel El Ouahch lies just outside the commune: keep it inside the frame
    extent = [min(bx[0], peak.x) / 1e3 - 1, max(bx[2], peak.x) / 1e3 + 1,
              min(bx[1], peak.y) / 1e3 - 1, max(bx[3], peak.y) / 1e3 + 1]
    masked = lambda a: np.where(m, a, np.nan)

    # ---------------- Figure 1
    elev = read_tif(INTERIM / "elev.tif").astype(float)
    # mean summer LST of the analysed pixels (data/grid.csv, the same values as the model's response)
    gd = pd.read_csv(ROOT / "data" / "grid.csv", usecols=["x", "y", "LST"])
    lst = np.full((h, w), np.nan)
    c = ((gd["x"] - tr.c) // RES).astype(int).to_numpy()
    r = ((tr.f - gd["y"]) // RES).astype(int).to_numpy()
    lst[r, c] = gd["LST"].to_numpy()

    # two maps side by side, colour bars below them; no location map (only the area studied)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.1, 4.3), sharey=True)
    fig.subplots_adjust(wspace=0.06)
    hbar = dict(orientation="horizontal", shrink=0.85, pad=0.13, aspect=30)
    ls = LightSource(azdeg=315, altdeg=45)
    # hillshade over the whole frame (p03b_relief.py), colour only inside the commune
    import rasterio
    from rasterio.features import geometry_mask
    with rasterio.open(INTERIM / "relief_frame.tif") as src:
        rel, rtr = src.read(1).astype(float), src.transform
    rh_, rw_ = rel.shape
    hs = ls.hillshade(np.nan_to_num(rel, nan=np.nanmean(rel)), vert_exag=2, dx=RES, dy=RES)
    ext = [rtr.c / 1e3, (rtr.c + rw_ * RES) / 1e3, (rtr.f - rh_ * RES) / 1e3, rtr.f / 1e3]
    inside = ~geometry_mask([commune.__geo_interface__], out_shape=rel.shape, transform=rtr)
    em = np.where(inside, rel, np.nan)
    ax.imshow(hs, extent=ext, cmap="gray", alpha=1.0)
    im = ax.imshow(em, extent=ext, cmap="terrain", alpha=0.65, vmin=np.nanpercentile(em, 1), vmax=np.nanpercentile(em, 99))
    cb = plt.colorbar(im, ax=ax, **hbar); cb.set_label("Elevation (m)")
    ax.set_title("(a) Relief (NASADEM)", loc="left")
    decorate(ax, commune, rivers, old, peak, extent, legend=True)

    # diverging scale centred on the commune mean: blue = cooler than the commune, red = warmer
    lo, hi, mu = np.nanpercentile(lst, 2), np.nanpercentile(lst, 98), float(gd["LST"].mean())
    raster_ax(ax2, lst, tr, "RdBu_r", None, None, "(b) Mean summer LST, 2015–2025",
              "LST (°C)", norm=TwoSlopeNorm(vmin=lo, vcenter=mu, vmax=hi), cbar_kw=hbar)
    decorate(ax2, commune, rivers, old, peak, extent)
    ax2.set_ylabel("")
    fig.savefig(FIGDIR / "fig_study_area_lst.pdf", dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGDIR / "fig_study_area_lst.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------- Figure 2
    layers = [("NDVI", masked(read_tif(INTERIM / "ndvi_mean.tif")), "RdYlGn", "(a) NDVI", "NDVI"),
              ("NDBI", masked(read_tif(INTERIM / "ndbi_mean.tif")), "RdGy_r", "(b) NDBI", "NDBI"),
              ("HW", masked(read_tif(INTERIM / "hw.tif")), "magma_r", "(c) Height-to-width ratio", "H/W"),
              ("SVF", masked(read_tif(INTERIM / "svf.tif")), "cividis", "(d) Sky view factor", "SVF")]
    fig, axs = plt.subplots(2, 2, figsize=(7.1, 6.6))
    for ax, (key, arr, cmap, title, lab) in zip(axs.ravel(), layers):
        lo, hi = np.nanpercentile(arr, 2), np.nanpercentile(arr, 98)
        if key == "HW":
            lo = 0.0
        raster_ax(ax, arr, tr, cmap, lo, hi, title, lab)
        decorate(ax, commune, rivers, old, peak, extent, legend=(key == "NDVI"))
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_predictors_maps.pdf", dpi=DPI, bbox_inches="tight")
    fig.savefig(FIGDIR / "fig_predictors_maps.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Figures 1 and 2 written to", FIGDIR)


if __name__ == "__main__":
    main()

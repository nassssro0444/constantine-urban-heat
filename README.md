# Mapping urban heat patterns in Constantine, Algeria: code and data

Code and data for the article *Mapping Urban Heat Patterns in Constantine, Algeria Using Remote Sensing,
3D Morphology, and Machine Learning*, by Samir Boughouas, Malika Rached Kanouni, Sara Zouad and
Nacereddine Ayad (manuscript for *Urban Climate*).

Archived on Zenodo: <https://doi.org/10.5281/zenodo.24848693> (this DOI covers all versions and always
resolves to the latest one).

The scripts rebuild every input of the article from public data (Landsat 8/9, NASADEM, OpenStreetMap,
Google Open Buildings, GHSL and WorldPop), assemble the 30 m pixel tables, and compute every number, table and
figure of the article. The pixel tables and the result files are included, so the model and the descriptive
results can be reproduced without downloading anything.

## Contents

| Path | What |
|---|---|
| `analysis/pipeline/common.py`, `p00_places.py` to `p08_describe.py` | The data pipeline (run order below) |
| `analysis/revision_analyses.py` | Random Forest, linear baselines and the model without SVF and H/W under five-fold spatial block cross-validation with nested tuning; impurity and permutation importance; partial dependence; Figures 4 and 5 |
| `data/grid.csv` | All 203,040 pixels (30 m) of the commune of Constantine |
| `data/sample.csv` | The 6,000 pixels used to train and evaluate the models (1,200 per NDVI quintile, seed 42) |
| `data/pipeline_summary.json` | Counts written by the pipeline (acquisitions, pixels, buildings, heights) |
| `data/interim/landsat_scenes.csv` | The 167 Landsat acquisitions considered (summer Tier 1, 2015 to 2025): scene identifiers, clear fraction over the commune, whether kept, read errors |
| `data/interim/commune_mask.tif`, `grid.json` | The 30 m study grid (WGS 84 / UTM zone 32N) and the commune mask |
| `data/interim/osm_named.geojson`, `osm_places.geojson` | Old city polygon and named places (OpenStreetMap), used by `p08_describe.py`; contact tags (e-mail, phone, website, address) removed |
| `data/interim/popdens.tif`, `share65.tif` | WorldPop 2020 population density and share aged 65 and over on the 30 m grid, used by `p08_describe.py` |
| `results/revision_results.json` | Every model result reported in the article |
| `results/describe.json`, `results/places_lst.csv` | Descriptive results: urban forms (Table 3), threshold check, hottest and coolest tenths, LST around named places |

### Columns of `grid.csv` and `sample.csv`

`x`, `y`: pixel center (m, WGS 84 / UTM zone 32N).
`LST`: mean summer land surface temperature (°C), Landsat 8/9 Collection 2 Level 2, clear observations of
June to August 2015 to 2025. `NDVI`, `NDBI`, `ALBEDO`, `ISA`: means over the same observations (ISA = 1 - FVC,
a proxy for the impervious fraction). `ELEV` (m) and `SLOPE` (degrees): NASADEM. `SVF`: sky view factor (0 to 1).
`HW`: street height-to-width ratio in a 90 m window. `DIST`: distance to the centroid of the old city (m).
`NOBS`: number of clear summer observations. In `grid.csv` only: `POPDENS` (residents per km², WorldPop 2020)
and `SOCVULN` (see the note below). The spatial blocks are not stored: `revision_analyses.py` makes them with
k-means on `x` and `y` (5 clusters, seed 42).

## Reproduce the results from the tables (no download)

Tested with Python 3.13 and the package versions in `requirements.txt`.

```
python -m pip install -r requirements.txt
python analysis/revision_analyses.py --sample data/sample.csv --grid data/grid.csv --n-jobs 8
python analysis/pipeline/p08_describe.py
```

`revision_analyses.py` writes `results/revision_results.json`, `paper/generated/numbers_data.tex` (one LaTeX
macro per number in the article) and Figures 4 and 5 in `paper/figures/generated/`. The nested tuning fits
about 1,200 forests of 500 trees; it took about one hour with 8 parallel jobs on a desktop computer. `--quick` runs a
short test of the code (its numbers are not those of the article).
`p08_describe.py` writes `results/describe.json`, `results/places_lst.csv` and `paper/generated/numbers_places.tex`.

## Rebuild everything from the public sources

Three files must be downloaded by hand into `data/raw/`:

- `data/raw/osm/algeria-261201.osm.pbf`: the Geofabrik extract of Algeria of 1 December 2026
  (<https://download.geofabrik.de/africa/algeria.html>). Geofabrik keeps dated extracts only for a limited time;
  a later extract gives slightly different buildings and streets, and therefore slightly different numbers.
- `data/raw/openbuildings/12f_buildings.csv.gz`: Google Open Buildings v3, S2 cell 12f
  (<https://sites.research.google/open-buildings/>).
- `data/raw/ghsl/GHS_BUILT_H_ANBH_E2018_GLOBE_R2023A_54009_100_V1_0_R5_C19.tif`: GHS-BUILT-H R2023A, average net
  building height 2018, tile R5_C19 (<https://ghsl.jrc.ec.europa.eu/download.php?ds=builtH>).

Landsat and NASADEM are read from the Microsoft Planetary Computer, and WorldPop is downloaded by the script.
Then run, in this order:

```
python analysis/pipeline/p01_osm.py          # OSM layers, study grid, commune mask
python analysis/pipeline/p02_landsat.py      # mean summer LST and spectral indices (long: about 200 scenes)
python analysis/pipeline/p03_dem.py          # elevation, slope, 5 m terrain
python analysis/pipeline/p03b_relief.py      # terrain for the relief map (Figure 1a only)
python analysis/pipeline/p04a_buildings.py   # building footprints and heights
python analysis/pipeline/p04_morphology.py   # sky view factor and H/W
python analysis/pipeline/p05_population.py   # WorldPop population
python analysis/pipeline/p06_tables.py       # grid.csv, sample.csv, data macros
python analysis/revision_analyses.py --sample data/sample.csv --grid data/grid.csv --n-jobs 8
python analysis/pipeline/p00_places.py       # named places
python analysis/pipeline/p08_describe.py     # urban forms, threshold check, descriptive numbers
python analysis/pipeline/p07_maps.py         # Figures 1 and 2
```

One acquisition (23 June 2022, path 194) could not be read from the Planetary Computer when we ran the pipeline
(HTTP 403 on two bands); it is listed in `landsat_scenes.csv`.

## Note: parts not used in the article

Some steps also compute a heat vulnerability index: the share aged 65 and over, an income proxy and `SOCVULN` in
`p05_population.py`, the index and its weight sensitivity in `revision_analyses.py` (when `--grid` is given), and
index classes around named places in `p08_describe.py`. The index belonged to an earlier draft and is not part of
the article. We left these parts in so that the code is exactly the code that produced the article's numbers.
Their outputs (`results/hvi_grid.csv`, `results/places_hvi.csv`, `fig_hvi_components.pdf`) are not used in the
article and are not included here.

## Licences

- Code: MIT (`LICENSE`).
- Data tables and result files (`data/`, `results/`): Open Database License (ODbL) 1.0 (`LICENSE-DATA.md`),
  because the commune boundary, the old city, the street widths, SVF and H/W are derived from OpenStreetMap
  (© OpenStreetMap contributors).
- Sources: Landsat 8/9 courtesy of the U.S. Geological Survey; NASADEM (NASA JPL); Google Open Buildings v3
  (CC BY 4.0 / ODbL); GHS-BUILT-H R2023A (European Commission, Joint Research Centre); WorldPop 2020 (CC BY 4.0).

## Versions

- 1.0.1: Figure 1 no longer has the location map of Algeria (the journal accepts only maps of the study area), so
  it shows (a) relief and (b) mean summer LST; the map rasters are saved at 300 dpi and the fonts are embedded
  as TrueType (`p07_maps.py`). No number, table or other figure changed.
- 1.0.0: first release.

## Citation

Please cite the article and this archive (`CITATION.cff`).

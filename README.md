# Mapping urban heat patterns in Constantine, Algeria: code and data

Code and data for the article *Mapping urban heat in Constantine, Algeria, with remote sensing, 3D
morphology and machine learning*, by Samir Boughouas, Malika Rached Kanouni, Sara Zouad and Nacereddine Ayad (manuscript).

Archived on Zenodo: <https://doi.org/10.5281/zenodo.24848693> (this DOI covers all versions and always
resolves to the latest one).

The scripts rebuild every input of the article from public data (Landsat 8/9, NASADEM, OpenStreetMap,
Google Open Buildings, GHSL, WorldPop and NOAA), assemble the 30 m pixel tables, and compute every number, table and
figure of the article. The pixel tables and the result files are included, so the model and the descriptive
results can be reproduced without downloading anything.

## Contents

| Path | What |
|---|---|
| `analysis/pipeline/common.py`, `p00_places.py` to `p08_describe.py` | The data pipeline (run order below) |
| `analysis/revision_analyses.py` | Random Forest, linear baselines and the model without SVF and H/W under five-fold spatial block cross-validation with nested tuning; impurity and permutation importance; partial dependence (`--pdp-only` recomputes this last part alone) |
| `analysis/building_cover.py` | Do SVF and H/W carry more than the amount of building? Random Forests with building cover in their place, building cover over windows of 30 to 330 m, and built-up pixels with a high and a low H/W compared at equal building cover and distance to the center (or within squares of 1 km), with the height and the width behind H/W |
| `analysis/buffer_test.py` | The scores of three of the forests when the training pixels closer than 300 m or 1 km to a held-out pixel are left out |
| `analysis/open_ground.py` | Share of the open ground crossed by a street or near the airfield, and its LST without those pixels |
| `analysis/text_numbers.py` | Small descriptive numbers quoted in the text (NDBI and albedo by urban form, elevation bands, orientation of the slopes, size of the blocks, residuals of neighboring pixels and others) |
| `analysis/acquisition_times.py`, `station_tmax.py` | Hour of the Landsat acquisitions, sun elevation and azimuth (Planetary Computer); daily maximum temperature at the airport station (NOAA). Both read the public service again |
| `analysis/global_cities.py` | Sign of the response of LST to building volume in the cities of Algeria, Morocco, Tunisia and Libya and by climate, counted in the open city table of Hu (2026, <https://doi.org/10.5281/zenodo.22281441>, CC BY 4.0), which it downloads |
| `analysis/figures_print.py` | Figures 1, 2, 4 and 5 of the article, readable in color and in black and white print |
| `data/grid.csv` | All 203,040 pixels (30 m) of the commune of Constantine |
| `data/sample.csv` | The 6,000 pixels used to train and evaluate the models (1,200 per NDVI quintile, seed 42) |
| `data/pipeline_summary.json` | Counts written by the pipeline (acquisitions, pixels, buildings, heights) |
| `data/interim/landsat_scenes.csv` | The 167 Landsat acquisitions considered (summer Tier 1, 2015 to 2025): scene identifiers, clear fraction over the commune, whether kept, read errors |
| `data/interim/commune_mask.tif`, `grid.json` | The 30 m study grid (WGS 84 / UTM zone 32N) and the commune mask |
| `data/interim/osm_named.geojson`, `osm_places.geojson` | Old city polygon and named places (OpenStreetMap), used by `p08_describe.py`; contact tags (e-mail, phone, website, address) removed |
| `data/interim/popdens.tif`, `share65.tif` | WorldPop 2020 population density and share aged 65 and over on the 30 m grid, used by `p08_describe.py` |
| `data/interim/bld_frac.tif` | Share of each 30 m pixel covered by buildings, used by `building_cover.py` and `text_numbers.py` |
| `data/interim/bld_height.tif`, `street_width.tif`, `street_cells.tif` | The parts of H/W in the 90 m window: mean building height (m), mean street width (m) and number of 5 m street cells; used by the same two scripts |
| `data/interim/elev.tif` | Elevation (NASADEM) on the 30 m grid, used by `text_numbers.py` for the orientation of the slopes |
| `data/interim/algeria_outline.geojson` | Outline of Algeria (Natural Earth), for the inset of Figure 1a |
| `data/interim/osm_streets.geojson` | Streets (OpenStreetMap), used by `open_ground.py` |
| `results/revision_results.json` | Results of the Random Forest, the linear models and the model without SVF and H/W; importance and partial dependence |
| `results/building_cover.json`, `buffer_test.json` | Results of `building_cover.py` and `buffer_test.py` |
| `results/heldout_predictions.csv` | LST of each sampled pixel predicted by the model trained without its spatial block |
| `results/open_ground.json`, `text_numbers.json`, `acquisition_times.json`, `station_tmax.json`, `global_cities.json` | Results of the scripts of the same names |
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
python analysis/building_cover.py --workers 5 --n-jobs 2
python analysis/buffer_test.py --n-jobs 8
python analysis/open_ground.py
python analysis/text_numbers.py
```

`revision_analyses.py` writes `results/revision_results.json`, `paper/generated/numbers_data.tex` (one LaTeX
macro per number) and first versions of Figures 4 and 5 in `paper/figures/generated/`. The nested tuning fits
about 1,200 forests of 500 trees; it took about one hour with 8 parallel jobs on a desktop computer. `--quick` runs a
short test of the code (its numbers are not those of the article).
`p08_describe.py` writes `results/describe.json`, `results/places_lst.csv` and `paper/generated/numbers_places.tex`.
`building_cover.py` takes about 16 minutes with 10 parallel jobs, and stops if the two forests of the article do not
come out with the scores stored in `results/revision_results.json`; `buffer_test.py` makes the same check and takes about one minute. The partial dependence alone takes about one minute:
`python analysis/revision_analyses.py --sample data/sample.csv --pdp-only`.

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
python analysis/pipeline/p07_maps.py         # first versions of Figures 1 and 2
python analysis/figures_print.py             # Figures 1, 2, 4 and 5 as printed; writes heldout_predictions.csv
python analysis/building_cover.py --workers 5 --n-jobs 2
python analysis/buffer_test.py --n-jobs 8
python analysis/open_ground.py
python analysis/acquisition_times.py         # reads the Planetary Computer again
python analysis/text_numbers.py              # uses the azimuth of the sun from acquisition_times.py
python analysis/station_tmax.py              # daily temperatures of the airport station (NOAA)
python analysis/global_cities.py             # city table of Hu (2026) on Zenodo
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
  (CC BY 4.0 / ODbL); GHS-BUILT-H R2023A (European Commission, Joint Research Centre); WorldPop 2020 (CC BY 4.0); Global Surface
  Summary of the Day (NOAA); Natural Earth (public domain); city table of J. Hu (2026, Zenodo, CC BY 4.0).

## Versions

- 1.1.0: the partial dependence is computed by its definition (`method="brute"` in scikit-learn; version 1.0 used the
  library's default for forests, `"recursion"`, which weights the branches of the trees by the training pixels). The
  curves of Figure 5 keep their directions, but most of the changes are smaller. Checks added for the article: building
  cover in place of SVF and H/W, and built-up pixels with a high and a low H/W compared at equal building cover
  (`building_cover.py`); the test repeated with a gap between training and held-out pixels (`buffer_test.py`); content of the class "open ground" (`open_ground.py`); acquisition times, station temperatures
  and small descriptive numbers; the cities of the region in an open global data set (`global_cities.py`). `p04_morphology.py` also writes the parts of H/W. Figures 1, 2, 4 and 5 redrawn so that
  they can be read in black and white (`figures_print.py`). New title of the article. The pixel tables, the scores of the
  models, the importance of the predictors and the results by urban form are unchanged.
- 1.0.1: Figure 1 redrawn: (a) relief and (b) mean summer LST; the map rasters are saved at 300 dpi and the fonts are
  embedded as TrueType (`p07_maps.py`). No number, table or other figure changed.
- 1.0.0: first release.

## Citation

Please cite the article and this archive (`CITATION.cff`).

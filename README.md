# Digital Earth Pacific Coastlines

This is a work-in-progress adaptation of [Digital Earth Australia (DEA)](https://github.com/GeoscienceAustralia/dea-coastlines) and [Digital Earth
Africa
Coastlines](https://github.com/digitalearthafrica/deafrica-coastlines) products
for 22 Pacific Island Countries and Territories, including American Samoa, Cook Islands,
Federated States of Micronesia, Fiji, French Polynesia, Guam, Kiribati, Marshall Islands,
Nauru, New Caledonia, Niue, Northern Mariana Islands, Palau, Papua New Guinea, Pitcairn Islands, Samoa, Solomon Islands, Tokelau, Tonga, Tuvalu, Vanuatu, and Wallis And Futuna.

Please refer to the following for a description of the
algorithms on which we based this work:

> Bishop-Taylor, R., Nanson, R., Sagar, S., Lymburner, L. (2021). Mapping
> Australia's dynamic coastline at mean sea level using three decades of Landsat
> imagery. _Remote Sensing of Environment_, 267, 112734. Available:
> https://doi.org/10.1016/j.rse.2021.112734

> Bishop-Taylor, R., Sagar, S., Lymburner, L., Alam, I., Sixsmith, J. (2019). Sub-pixel waterline extraction: characterising accuracy and sensitivity to indices and spectra. _Remote Sensing_, 11 (24):2984. Available: https://doi.org/10.3390/rs11242984

We have adapted the algorithms where necessary to account for differences in the
study area and the available input datasets, as well as for performance. A full
writeup is in process.

The product is visible on the [Digital Earth Pacific](https://digitalearthpacific.org) [map interface](https://maps.digitalearthpacific.org).

## Data sources

Land areas used to define where coastlines are mapped come from
[GADM](https://gadm.org) 4.1, plus a small number of islands that GADM leaves
out, taken from [OpenStreetMap](https://www.openstreetmap.org/copyright)
(© OpenStreetMap contributors, [ODbL](https://opendatacommons.org/licenses/odbl/))
via [Overture Maps](https://overturemaps.org). See `_osm_land_additions` in
`dep_coastlines/grid.py`.


## How the processing works

Processing runs in three stages. Each runs once per tile of the analysis grid,
except the last:

1. **Mosaics** (`scripts/create_mosaic.py`): finds Landsat scenes, removes
   cloud and scenes outside a mid-tide range, and makes annual and three-year
   median mosaics.
2. **Coastlines** (`scripts/create_coastlines.py`): masks remaining cloud
   with a fitted model, traces a shoreline for each year, and measures rates
   of change along it.
3. **Continental** (`scripts/continental.py`): merges all tiles, adds
   hotspots, builds map tiles, and uploads the result.

At scale, each stage runs as an Argo Workflow in `.argo/`. Each script can
also be run for a single tile on your own machine (see
[Running a single tile](#running-a-single-tile)).

## Setup

```bash
uv sync
```

You will also need:

- **AWS credentials** that can write to the `dep-public-staging` bucket and
  read the requester-pays USGS Landsat bucket.
- **Tide model data** in `data/raw/tidal_models`. Download the clipped copy
  the same way the Docker image does:

  ```bash
  wget -nH -r --cut-dirs=1 -P data -i data/tide_data_urls.txt
  ```

  To rebuild that copy from the original FES2022b files, see
  [Tide model data](#tide-model-data).
- **The analysis grid** on S3. It already exists for the current
  minor version (see [Generating the grid and land raster](#generating-the-grid-and-land-raster)).

Argo runs the Docker image `ghcr.io/digitalearthpacific/dep-coastlines`.
GitHub Actions builds it for each push to `main` and for each tag, tagged
with `git describe --tags`. Pass that tag as the `image-tag` parameter. The
image holds the code and `dep_coastlines/config.py`, so **rebuild the image
after any change to `config.py`**.

## Where the settings live

Versions and years are set only in `dep_coastlines/config.py`. The scripts
and Argo workflows read them from there.

There is one version, `VERSION` (e.g. `0.9.0`). The grid, mosaics and cloud
model use only its minor version (`0.9`), so they are shared by every patch
release. The coastlines and published layers use the full version.

| Change | Bump | What runs again |
|--------|------|-----------------|
| A coastline or continental fix, or a new year | Patch, e.g. `0.9.0` → `0.9.1` | Coastlines and continental (and recent mosaics for a new year) |
| The mosaic method, land areas or tide model | Minor, e.g. `0.9.1` → `0.10.0` | Everything, from the grid on |

The years are set by `MOSAIC_DATETIME` (the full period of mosaics, e.g.
`1999/2025`) and `VECTOR_START_YEAR` / `VECTOR_END_YEAR` (the years of
coastlines; the end year is also the rates-of-change baseline).

## Running everything from scratch

Use this for a new minor version. For a patch release that only changes the
coastlines, bump the patch and start at step 5. Argo commands assume you are
in the repo root. Each workflow needs `-p image-tag=<tag>`, the tag of an image built
from the code you want to run.

1. **Set `VERSION` and the years** in `dep_coastlines/config.py`, then tag
   and push so a new image is built.
2. **Build the grid and land raster** for the new minor version:
   `python -m dep_coastlines.grid`.
3. **Make the mosaics** for every tile and year:

   ```bash
   argo submit .argo/raster.yml
   ```

   Rerunning skips tiles that already finished. Check progress with
   [`print_tasks.py`](#checking-progress).
4. **Fit the cloud model** for the new mosaics. This reads the mosaics,
   so it runs after step 3. It needs the training points in
   `data/cloud_model_training_points.gpkg`:

   ```bash
   python scripts/cloud_model/prep_training_data.py
   python scripts/cloud_model/fit_model.py
   ```

   Commit the new `dep_coastlines/cloud_model/cloud_model_<minor version>.joblib`,
   then tag and push for a new image. The coastlines workflow checks for
   the model first, and stops with an error naming these steps if it is
   missing.
5. **Make the coastlines** for every tile:

   ```bash
   argo submit .argo/vector.yml
   ```

6. **Merge into continental layers** and upload them to
   `dep-public-staging/dep_ls_coastlines/processed/<VERSION>/`:

   ```bash
   argo submit .argo/continental.yml
   ```

7. **Validate** the release against hand-digitised shorelines (see
   [Validating a release](#validating-a-release)) and compare the results
   with the last release.
8. **Publish** the map tiles to the public data bucket:

   ```bash
   argo submit .argo/copy_output_to_dep_open_data_bucket.yaml -p version=<VERSION>
   ```

## Adding a new calendar year

Use this once a year to add the latest year (2026 in the example below). The
mosaic version and cloud model stay the same. Only the mosaics that change
are rewritten:

- the annual mosaics for the previous year and the new year. The previous
  year is redone because it was likely made before all of its scenes were
  available.
- the three-year mosaics that contain those years (2023/2025, 2024/2026 and
  2025/2027).

Tides are still modelled over the full period. Adding a year moves the tide
range slightly, but older mosaics keep the range they were made with. This
is accepted to avoid reprocessing everything.

1. **Check the last full run finished.** The update only rewrites recent
   years, and afterwards every tile is marked complete for the new period.
   Tiles that failed before would then be skipped by later runs. This
   should print `[]` (with the period before you change it):

   ```bash
   python scripts/print_tasks.py --dataset-id coastlines/interim/mosaic \
     --datetime 1999/2025
   ```

   If it lists tiles, rerun `.argo/raster.yml` with the current config
   first.
2. **Update `dep_coastlines/config.py`**: set `MOSAIC_DATETIME` to
   `1999/2026` and `VECTOR_END_YEAR` to `2026`, and bump the patch of
   `VERSION`.
   Tag and push for a new image.
3. **Rewrite the recent mosaics**. Years outside `MOSAIC_DATETIME` stop with
   an error, which catches an image built before step 2:

   ```bash
   argo submit .argo/raster.yml \
     -p years=2025_2026 -p overwrite=True
   ```

4. **Make the coastlines** for every tile. The output path includes the end
   year, so every tile runs again:

   ```bash
   argo submit .argo/vector.yml
   ```

5. **Merge, validate and publish**, as in steps 6 to 8 above.

## Validating a release

Validation compares the coastlines of `VERSION` with shorelines digitised by
hand, in two ways:

- **Shoreline positions**, using lines digitised from 30 cm NRCS orthoimagery
  (2022 and 2023) of Guam, American Samoa, the Northern Mariana Islands and
  the Marshall Islands, plus a 2012 WorldView image of the Federated States
  of Micronesia. `validation/annual_validation.py` measures the
  distance between each line and the coastline of the same year.
- **Rates of change**, using lines digitised from annual Sentinel-2 mosaics
  (2017 to 2024) at selected sites, in
  `data/validation/s2_validation_lines_2.gpkg`.
  `validation/roc_validation.py` compares their rate of change with the
  coastlines' rate over the same years.

The validation lines are kept locally under `data/validation/`, which is not
in git. The coastlines are read from the continental GeoPackage at
`data/processed/<VERSION>/dep_ls_coastlines_<VERSION>.gpkg`. If the
continental merge ran on Argo, download it first from
`dep-public-staging/dep_ls_coastlines/processed/<VERSION>/`. The per-tile
coastline rasters are read from S3.

Run all the steps from the repository root with:

```bash
bash validation/process_validation.sh
```

Results are written to `data/validation/<VERSION>/` (the lines of difference
and rates of change comparisons, plus `annual_stats.csv` and
`roc_validation_summary.csv`). Figures go to `docs/validation/<VERSION>/`.

To add validation sites, the scripts in `validation/data_prep/` make the
imagery to digitise from: `s2_annual_composites.py` makes the Sentinel-2
mosaics, and `filter_nrcs_ortho_by_tides.py` finds the parts of each
orthoimage taken near mean tide. Run them with `PYTHONPATH=.` from the
repository root, since they import `validation.util`.

## Checking progress

Each task writes a status file next to its outputs. `print_tasks.py` lists
the tiles that still need processing, as JSON. Argo uses it to decide what to
run. With only `--dataset-id`, it uses the version and period in `config.py`:

```bash
python scripts/print_tasks.py --dataset-id coastlines/interim/mosaic
python scripts/print_tasks.py --dataset-id coastlines/interim/coastlines
```

Add `--retry-errors False` to leave out tiles that failed, or
`--skip-completed False` to list every tile.

## Running a single tile

Tiles are named by `--column` and `--row` in the analysis grid. Versions and
years default to those in `config.py`.

```bash
# Mosaics; add --years 2025_2026 --overwrite True to rewrite recent years only
python scripts/create_mosaic.py --column 63 --row 19

# Coastlines and rates of change
python scripts/create_coastlines.py --column 63 --row 19

# Continental merge (after all tiles are done); see --help for options
python scripts/continental.py
```

## Other tools

### Tide model data

`scripts/download_fes2022b.sh` downloads the global
[FES2022b tide model from AVISO](https://www.aviso.altimetry.fr/en/data/products/auxiliary-products/global-tide-fes/release-fes22.html)
(doi:[10.24400/527896/a01-2024.004](https://doi.org/10.24400/527896/a01-2024.004)),
which needs an AVISO account. `scripts/clip_tide_data.py` then clips it to
the Pacific, uploads it to S3, and writes `data/tide_data_urls.txt`:

```bash
scripts/download_fes2022b.sh
python scripts/clip_tide_data.py \
  data/fes2022b \
  --output-dir data/raw/tidal_models/fes2022b \
  --copy-to-s3 \
  --write-urls-to-file
```

### Generating the grid and land raster

The study area is defined by two files that are built once and stored on S3
under `dep_ls_coastlines/raw/grid/<version>/` in the project bucket, where
`<version>` is the minor version of `VERSION` in `dep_coastlines/config.py`
with dots replaced by dashes (e.g. `0-9`):

- `buffered_coastline_grid.gpkg`: the study area split into tiles
- `coastlines_aoi.tif`: the land raster used during cleaning

These are not built automatically, but probably already exist for the current
version. A built version is never replaced, because existing outputs were made
with it. To build a new one (for example, after adding to `_osm_land_additions`
in `dep_coastlines/grid.py`), bump the minor of `VERSION` and run:

```bash
python -m dep_coastlines.grid
```

This needs S3 write access. Changes to the land areas have no effect until a
new version is built.

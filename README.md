# Digital Earth Pacific Coastlines

This project creates a time series of coastline positions across 22 Pacific Island Countries and Territories using the archive of Landsat satellite data. Output includes annual water's edge shoreline positions as well as analysis of the rate of change over time at regular intervals. The current version of the product is deployed on the [Digital Earth Pacific map viewer](https://maps.digitalearthpacific.org).

The methods used are an adaptation of those developed for [Digital Earth Australia (DEA)](https://github.com/GeoscienceAustralia/dea-coastlines) and [Digital Earth
Africa Coastlines](https://github.com/digitalearthafrica/deafrica-coastlines) products. Please refer to the following for a description of the
algorithms on which we based this work:

> Bishop-Taylor, R., Nanson, R., Sagar, S., Lymburner, L. (2021). Mapping
> Australia's dynamic coastline at mean sea level using three decades of Landsat
> imagery. _Remote Sensing of Environment_, 267, 112734. Available:
> https://doi.org/10.1016/j.rse.2021.112734

> Bishop-Taylor, R., Sagar, S., Lymburner, L., Alam, I., Sixsmith, J. (2019). Sub-pixel waterline extraction: characterising accuracy and sensitivity to indices and spectra. _Remote Sensing_, 11 (24):2984. Available: https://doi.org/10.3390/rs11242984

We have adapted the algorithms where necessary to account for differences in the study area and the available input datasets, as well as for performance.

## Data sources

### Inputs to the product

- **Landsat imagery**: Landsat 5, 7, 8 and 9 Collection 2 Level-2 surface
  reflectance, courtesy of the U.S. Geological Survey. Found with the
  [USGS LandsatLook STAC API](https://landsatlook.usgs.gov/stac-server) and
  read from Amazon S3 storage.
- **Tide heights**: the
  [FES2022b ocean tide model](https://www.aviso.altimetry.fr/en/data/products/auxiliary-products/global-tide-fes/release-fes22.html)
  (doi:[10.24400/527896/a01-2024.004](https://doi.org/10.24400/527896/a01-2024.004)),
  produced by NOVELTIS, LEGOS, CLS and CNES and distributed by AVISO. The
  extrapolated version is used, clipped to the Pacific (see
  [Updating the tide model data](#updating-the-tide-model-data)).
- **Land areas**, which define where coastlines are mapped:
  [GADM](https://gadm.org) 4.1, plus a small number of islands that GADM
  leaves out, taken from
  [OpenStreetMap](https://www.openstreetmap.org/copyright)
  (© OpenStreetMap contributors,
  [ODbL](https://opendatacommons.org/licenses/odbl/)) via
  [Overture Maps](https://overturemaps.org). See `_osm_land_additions` in
  `dep_coastlines/grid.py`.
- **Land to add during cleaning**: hand-drawn polygons of land the GADM land
  raster is missing, such as newly formed islands, in
  `data/land_areas_to_add.gpkg`. They are marked as land when each tile's
  coastlines are made, so changes take effect at the next coastlines run.
- **Atoll maps**, used to find shorelines and rates of change points that face
  an atoll lagoon, where the tide model is less accurate: the MCRMP "Atolls
  of the World" maps (Andréfouët et al. 2023) from IRD's DataSuds
  ([Atolls of Pacific Ocean](https://doi.org/10.23708/OS20O0) and
  [Atolls of France](https://doi.org/10.23708/LHTEVZ), version 1.1,
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)),
  read by the continental step from a GeoParquet copy on
  [Source Cooperative](https://source.coop/numbersandstrings/mcrmp-atolls).
  Features facing a lagoon get the certainty `lagoon side`, and
  those whose side can't be told get `unclear side` (see
  `dep_coastlines/lagoon_identification.py`).
- **Exclusive economic zones**, used to label each feature with its country
  or territory: the [Marine Regions](https://www.marineregions.org) EEZ
  boundaries from the Flanders Marine Institute
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **Cloud model training points**: labelled by the project team, kept in
  in `scripts/cloud_model/cloud_model_training_points.gpkg`.
- **Areas to exclude**: drawn by the project team where coastlines are
  known to be wrong (e.g. inland water, lava flows), in
  `data/areas_to_exclude.gpkg`. Shorelines and rates of change points in
  them get the area's reason (e.g. `lava`) as their certainty, replacing any
  lagoon side certainty. Changes take effect at the next continental run.

### Validation data

- **Sentinel-2 imagery**: Copernicus Sentinel-2 Level-2A data (2017 to
  2024), found with [Earth Search](https://earth-search.aws.element84.com/v1).
  Contains modified Copernicus Sentinel data. Rates-of-change validation
  lines were digitised from annual mosaics of it.
- **Orthoimagery**: 30 cm orthoimagery (2022 and 2023) from the
  [USDA Natural Resources Conservation Service](https://nrcsgeoservices.sc.egov.usda.gov),
  for Guam, American Samoa, the Northern Mariana Islands and the Marshall
  Islands.
- **WorldView imagery**: a 2012 WorldView scene of the Federated States of
  Micronesia (© Maxar).

The lines digitised from this imagery are in `validation/lines/`.


## How the processing works

Processing runs in three stages. Each runs once per tile of the analysis grid,
except the last:

1. **Mosaics** (`scripts/create_mosaic.py`): finds Landsat scenes, removes
   cloud and scenes outside a mid-tide range, and makes annual and three-year
   median mosaics.
2. **Coastlines** (`scripts/create_coastlines.py`): masks remaining cloud
   with a fitted model, traces a shoreline for each year, and measures rates
   of change along it.
3. **Continental** (`scripts/continental.py`): merges all tiles, flags
   features that face atoll lagoons or fall in areas to exclude, adds
   hotspots, builds map tiles, and uploads the result.

Each stage runs as an Argo Workflow in `.argo/`. Two steps (building the grid and
validation) run on your own machine.

## Setup

To run steps locally you will need the Python environment (`uv sync`) and, for
anything that writes output, AWS credentials that can write to the
`dep-public-staging` bucket.

The workflows use the Docker image `ghcr.io/digitalearthpacific/dep-coastlines`.
It is built on each push to `main` and for each tag, tagged
with `git describe --tags`. Pass that tag as the `image-tag` parameter. The
image holds the code, `dep_coastlines/config.py`, the tide model data,
`data/land_areas_to_add.gpkg` and `data/areas_to_exclude.gpkg`, so
**rebuild the image after any change to these files**.

## Where the settings live

Versions and years are set by `VERSION` in `dep_coastlines/config.py`.
There is one version, but it is used differently in different processing steps.
The grid and mosaics use only its minor version (`0.9`), so they are shared
by every patch release. The cloud model, coastlines and published layers use
the full version.

| Change | Bump | What runs again |
|--------|------|-----------------|
| A coastline or continental fix, new cloud model training points, new land to add during cleaning, or a new year | Patch, e.g. `0.9.0` → `0.9.1` | Cloud model, coastlines and continental (and recent mosaics for a new year) |
| The mosaic method, the grid's land areas (`_osm_land_additions`) or tide model | Minor, e.g. `0.9.1` → `0.10.0` | Everything, from the grid on |

The years are set by `MOSAIC_DATETIME` (the full period of mosaics, e.g.
`1999/2025`) and `VECTOR_START_YEAR` / `VECTOR_END_YEAR` (the years of
coastlines; the end year is also the rates-of-change baseline).

## Validating a release

Validation compares the coastlines of `VERSION` with shorelines digitised by
hand, in two ways:

- **Shoreline positions**, using lines digitised from 30 cm NRCS orthoimagery
  (2022 and 2023) of Guam, American Samoa, the Northern Mariana Islands and
  the Marshall Islands, plus a 2012 WorldView image of the Federated States
  of Micronesia. `validation/annual_validation.py` measures the
  distance between each line and the coastline of the same year.
- **Rates of change**, using lines digitised from annual Sentinel-2 mosaics
  (2017 to 2024) at selected sites.
  `validation/roc_validation.py` compares their rate of change with the
  coastlines' rate over the same years.

The digitised lines are in `validation/lines/`. The coastlines come from the
continental GeoPackage of `VERSION`. It is downloaded from
`dep-public-staging/dep_ls_coastlines/processed/<VERSION>/` to
`data/processed/<VERSION>/` the first time (a few GB), and reused after that.
The per-tile coastline rasters are read from S3.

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

## Adding cloud model training points

The cloud model learns what cloud and other noise look like in the mosaics
from labelled points in `scripts/cloud_model/cloud_model_training_points.gpkg`.
Add points where cloud is left in the coastlines, or where clear areas are
wrongly masked as cloud.

1. **Open the mosaic** you are labelling in QGIS. Each band is a
   cloud-optimised GeoTIFF that QGIS can open by its address (Layer → Add
   Raster Layer → Protocol: HTTP(S)), for example the red band of tile
   column 63, row 19 for 2020:

   ```
   https://dep-public-staging.s3.us-west-2.amazonaws.com/dep_ls_coastlines/interim/mosaic/0-9/063/019/2020/dep_ls_coastlines_mosaic_063_019_2020_red.tif
   ```

   Replace `0-9` with the minor version, the tile numbers, and both
   `2020`s with the period (`2019_2021` for a three-year mosaic). Load
   `red`, `green` and `blue` for a true-colour view; the other bands
   (e.g. `twndwi`, `count`) are named the same way.
2. **Add points** to the GeoPackage, labelling them on the mosaic of the
   period they belong to. Each point needs:

   | Field | Value |
   |-------|-------|
   | `code` | What the point shows. Cloud: `cloud` or `noise`. Not cloud: `land`, `bare_terrain`, `built`, `coast`, `surf`, `water`, `clean_water`, `deep_ocean` or `noisy_water`. |
   | `time` | The mosaic period, e.g. `2020` or `2019/2021`. Several can be separated by commas, e.g. `2003, 2019/2021`. |
   | `column`, `row` | The tile, e.g. `63` and `19`. |

   Label clear areas as well as cloud, especially those that look like
   cloud (e.g. surf and bright sand), so the model learns the difference.
   The classes and which of them count as cloud are set in
   `scripts/cloud_model/fit_model.py`.
3. **Commit the GeoPackage**, bump the patch of `VERSION`, and make a
   coastlines release. The coastlines workflow fits a new model with the new points.

## Other tools

### Running a single tile locally

Useful for debugging. Running the mosaics also needs the tide model data in
`data/raw/tidal_models` (a copy clipped to the Pacific, as the Docker image
uses) and AWS credentials that can read the requester-pays USGS Landsat
bucket:

```bash
wget -nH -r --cut-dirs=1 -P data -i data/tide_data_urls.txt
```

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

### Updating the tide model data

The Docker image and local runs use a copy of FES2022b clipped to the
Pacific. To remake it, e.g. for a new tide model release,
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

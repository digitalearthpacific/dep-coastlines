"""Configuration information"""

import os
from pathlib import Path

BUCKET = "dep-public-staging"
"""str: The name of the output bucket used for interim data (mosaics and coastline tiles)."""


OUTPUT_CRS = 3832
"""int: The EPSG code of the output CRS."""

REGION = "us-west-2"
"""str: The AWS region of the output bucket."""

HTTPS_PREFIX = f"https://{BUCKET}.s3.{REGION}.amazonaws.com"
"""str: The https domain for output data."""

VERSION = "0.9.1"
"""str: The product version, as "<major>.<minor>.<patch>". Bump the patch
for a new coastlines release on the same mosaics (a coastline fix or a new
year). Bump the minor to remake everything (grid, mosaics, cloud model and
coastlines), e.g. for a new mosaic method or new land areas."""

_MINOR_VERSION = ".".join(VERSION.split(".")[:2])

GRID_VERSION = _MINOR_VERSION
"""str: The version of the analysis grid and area of interest raster. A built
version is never changed."""

MOSAIC_VERSION = _MINOR_VERSION
"""str: The version of the mosaics, shared by every patch release."""
MOSAIC_DATASET_ID = "coastlines/interim/mosaic"
MOSAIC_DATETIME = "1999/2025"
"""str: The full period of mosaics, as "<first year>/<last year>". Processed
in one run since tide filtering uses the full time series."""

VECTOR_VERSION = VERSION
"""str: The version of the coastlines and the published continental layers."""
VECTOR_DATASET_ID = "coastlines/interim/coastlines"
VECTOR_START_YEAR = 1999
"""int: The first year of coastlines, also the base year for rates of change."""
VECTOR_END_YEAR = 2025
"""int: The last year of coastlines."""
VECTOR_DATETIME = f"{VECTOR_START_YEAR}/{VECTOR_END_YEAR}"

CLOUD_MODEL_VERSION = VERSION
"""str: The version of the cloud model. It is fitted for each release, so new
training points are used by the next release. The fit has a fixed seed, so
the same points and mosaics give the same model."""
_CLOUD_MODEL_FOLDER = (
    f"dep_ls_coastlines/interim/cloud_model/{CLOUD_MODEL_VERSION.replace('.', '-')}"
)
CLOUD_MODEL_KEY = f"{_CLOUD_MODEL_FOLDER}/cloud_model.joblib"
"""str: Where the fitted cloud model is kept in `BUCKET`. It is fitted once
per release by scripts/cloud_model/fit_model.py and never replaced."""
CLOUD_MODEL_URL = f"{HTTPS_PREFIX}/{CLOUD_MODEL_KEY}"
"""str: The https address of the fitted cloud model."""
CLOUD_MODEL_TRAINING_DATA_KEY = f"{_CLOUD_MODEL_FOLDER}/training_data.csv"
"""str: Where the mosaic values at the training points, used to fit the
cloud model, are kept in `BUCKET`."""

DATASET_DEFAULTS = {
    MOSAIC_DATASET_ID: (MOSAIC_VERSION, MOSAIC_DATETIME),
    VECTOR_DATASET_ID: (VECTOR_VERSION, VECTOR_DATETIME),
}
"""dict: The current version and full period of each per-tile dataset."""
MINIMUM_VALID_OBSERVATIONS = 15
"""int: The number of years a rates-of-change point needs valid observations
for to be marked "good". DE Africa Coastlines uses 15 (of 22 years). DEA
Coastlines used 25 (of 34), later 75% of years so short periods still have
good points. 75% of our 27 years (20) marks most points on cloudy atolls like
Tarawa, where early Landsat years are patchy, as insufficient."""

TIDE_MODEL = "FES2022_extrapolated"
"""str: The pyTMD tide model name. The extrapolated FES2022 ocean tide fills
gaps along coastlines that the standard version leaves empty."""

OVERTURE_RELEASE = "2026-12-16.0"
"""str: The Overture Maps release that missing land is read from when the
grid is rebuilt. Overture only keeps recent releases, so this may need to be
moved forward before a rebuild."""

STAC_CATALOG_URL = os.getenv(
    "STAC_CATALOG_URL", "https://landsatlook.usgs.gov/stac-server"
)
STAC_COLLECTIONS = os.getenv("STAC_COLLECTIONS", "landsat-c2l2-sr").split(",")

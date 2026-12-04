import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rioxarray as rx
import xarray as xr
from dask.distributed import Client
from dep_tools.task import NoOutputError
from shapely.geometry import box

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.config import CLOUD_MODEL_FILE, HTTPS_PREFIX, VECTOR_DATASET_ID
from dep_coastlines.grid import _check_on_s3, remote_aoi_raster_path
from dep_coastlines.io import MultiyearMosaicLoader
from dep_coastlines.vector import (
    Cleaner,
    add_attributes,
    calculate_rates_of_change,
    calculate_roc_stats,
)

# A small island in the northwest corner of tile (63, 19), in Fiji. The
# window is in pixels of the tile's 30 m grid and in its CRS (EPSG:32660).
TILE_ID = (63, 19)
PIXEL_WINDOW = dict(x=slice(0, 350), y=slice(0, 600))
WINDOW_BOUNDS = (561_570, -2_060_910, 572_070, -2_042_910)

# Released outputs of the whole pipeline, used as realistic inputs to the
# rates of change functions.
EXISTING_VECTOR_VERSION = "0.8.4dev4"
EXISTING_VECTOR_YEARS = "1999/2025"


# Fixtures
@pytest.fixture(scope="module")
def existing_output_url() -> str:
    itempath = coastlineItemPath(
        VECTOR_DATASET_ID, EXISTING_VECTOR_VERSION, time=EXISTING_VECTOR_YEARS
    )
    return f"{HTTPS_PREFIX}/{itempath.path(TILE_ID, ext='')}"


@pytest.fixture(scope="module")
def existing_coastlines(existing_output_url) -> gpd.GeoDataFrame:
    return gpd.read_file(f"{existing_output_url}.gpkg", bbox=WINDOW_BOUNDS).clip(
        box(*WINDOW_BOUNDS)
    )


@pytest.fixture(scope="module")
def existing_roc_points(existing_output_url) -> gpd.GeoDataFrame:
    return gpd.read_file(f"{existing_output_url}_roc.gpkg", bbox=WINDOW_BOUNDS)


@pytest.fixture(scope="module")
def existing_water_index(existing_output_url) -> xr.DataArray:
    raster = rx.open_rasterio(f"{existing_output_url}.tif", chunks=True)
    assert isinstance(raster, xr.DataArray)
    # Each band is a year, named in the band descriptions
    years = list(raster.attrs["long_name"])
    return (
        raster.rio.clip_box(*WINDOW_BOUNDS)
        .assign_coords(band=years)
        .rename(band="year")
        .compute()
    )


@pytest.fixture(scope="module")
def rates_of_change(existing_coastlines, existing_water_index) -> gpd.GeoDataFrame:
    return calculate_rates_of_change(
        contours=existing_coastlines.copy(),
        water_index=existing_water_index.copy(),
        water_index_name="twndwi",
    )


# calculate_rates_of_change
def test_rates_of_change_has_distance_for_every_year(
    rates_of_change, existing_coastlines
):
    years = existing_coastlines.year.unique()
    expected = {f"dist_{year}" for year in years}
    assert len(rates_of_change) > 0
    assert expected <= set(rates_of_change.columns)


def test_rates_of_change_adds_regression_and_angle_columns(rates_of_change):
    expected = {"rate_time", "sig_time", "se_time", "outl_time", "angle_mean"}
    assert expected <= set(rates_of_change.columns)


def test_rates_of_change_points_lie_on_latest_coastline(
    rates_of_change, existing_coastlines
):
    latest = existing_coastlines.loc[
        existing_coastlines.year == existing_coastlines.year.max()
    ]
    distances = rates_of_change.distance(latest.union_all())
    assert distances.max() < 1


def test_rates_of_change_points_are_30m_apart(rates_of_change):
    nearest = rates_of_change.sjoin_nearest(
        rates_of_change, exclusive=True, distance_col="spacing"
    )
    assert nearest.spacing.median() == pytest.approx(30, abs=1)


def test_rates_of_change_index_is_unique_geohash(rates_of_change):
    assert rates_of_change.index.name == "uid"
    assert rates_of_change.index.is_unique
    assert (rates_of_change.index.str.len() == 10).all()


def test_rates_of_change_accepts_string_years(
    existing_coastlines, existing_water_index, rates_of_change
):
    coastlines = existing_coastlines.copy()
    coastlines["year"] = coastlines.year.astype(str)
    output = calculate_rates_of_change(
        contours=coastlines,
        water_index=existing_water_index.copy(),
        water_index_name="twndwi",
    )
    assert output.index.equals(rates_of_change.index)


@pytest.mark.xfail(strict=True, reason="changes the year type of the input")
def test_rates_of_change_does_not_change_inputs(
    existing_coastlines, existing_water_index
):
    coastlines = existing_coastlines.copy()
    water_index = existing_water_index.copy()
    calculate_rates_of_change(
        contours=coastlines, water_index=water_index, water_index_name="twndwi"
    )
    assert coastlines.year.dtype == existing_coastlines.year.dtype
    assert water_index.year.dtype == existing_water_index.year.dtype


# calculate_roc_stats
@pytest.mark.parametrize(
    "point, expected_certainty",
    [
        (dict(), "good"),
        (dict(rate_time=-250), "extreme value (> 200 m)"),
        (dict(angle_std=45), "high angular variability"),
        # Later rules take priority over earlier ones
        (dict(rate_time=250, angle_std=45), "high angular variability"),
        (dict(missing_years=3), "good"),
        (dict(missing_years=4), "insufficient observations"),
        (dict(angle_std=45, missing_years=4), "insufficient observations"),
    ],
)
def test_roc_stats_certainty(point, expected_certainty):
    # Ten years of data, so 7 valid years (75%, rounded down) are needed
    years = range(2000, 2010)
    missing_years = years[: point.get("missing_years", 0)]
    distances = {
        f"dist_{year}": [np.nan if year in missing_years else 1.0] for year in years
    }
    ratesofchange = pd.DataFrame(
        distances
        | dict(rate_time=[point.get("rate_time", 1)])
        | dict(angle_std=[point.get("angle_std", 0)])
        # Missing years are always listed as outliers by calculate_regressions
        | dict(outl_time=[" ".join(str(year) for year in missing_years)])
    )
    output = calculate_roc_stats(ratesofchange, initial_year=2000)
    assert output.certainty.iloc[0] == expected_certainty


# add_attributes
def test_add_attributes_adds_eez_territory(existing_coastlines, existing_roc_points):
    coastlines, roc_points = add_attributes(
        existing_coastlines.drop(columns="eez_territory"),
        existing_roc_points.drop(columns="eez_territory").set_index("uid"),
    )
    assert (coastlines.eez_territory == "FJI").all()
    assert (roc_points.eez_territory == "FJI").all()
    assert coastlines.index.name == "year"


# Cleaner
# The analysis grid and AOI raster are needed to find land, and are only
# available once built for the current grid version.
def _grid_is_built() -> bool:
    try:
        _check_on_s3(remote_aoi_raster_path)
    except FileNotFoundError:
        return False
    return True


needs_grid = pytest.mark.skipif(
    not _grid_is_built(), reason="the analysis grid is not built on S3"
)

# The 0.9 mosaics and cloud model aren't made yet
CLEANER_MOSAIC_VERSION = "0.8.1"
CLEANER_MODEL_FILE = CLOUD_MODEL_FILE.with_name("cloud_model_0.8.1.joblib")


@pytest.fixture(scope="module")
def dask_client():
    # The cloud model predicts using a Dask client
    with Client(processes=False) as client:
        yield client


@pytest.fixture(scope="module")
def mosaics() -> list[xr.Dataset]:
    area = gpd.GeoDataFrame(
        dict(epsg=[32660]),
        geometry=[box(178, -18, 179, -17)],
        index=pd.MultiIndex.from_tuples([TILE_ID], names=["column", "row"]),
        crs=4326,
    )
    loader = MultiyearMosaicLoader(2019, 2023, version=CLEANER_MOSAIC_VERSION)
    output = loader.load(area)
    assert isinstance(output, list)
    return [mosaic.isel(PIXEL_WINDOW) for mosaic in output]


@pytest.fixture(scope="module")
def cleaner_output(dask_client, mosaics):
    return Cleaner(model_file=CLEANER_MODEL_FILE).process(mosaics)


@needs_grid
def test_cleaner_returns_water_index_for_each_year(cleaner_output, mosaics):
    water_index, _, _ = cleaner_output
    assert list(water_index.data_vars) == list(mosaics[0].year.values)
    assert water_index.rio.crs == mosaics[0].rio.crs


@needs_grid
def test_cleaner_returns_coastlines_for_each_year(cleaner_output, mosaics):
    _, coastlines, _ = cleaner_output
    assert set(coastlines.index.astype(str)) == set(mosaics[0].year.values)
    assert {"certainty", "eez_territory"} <= set(coastlines.columns)


@needs_grid
def test_cleaner_returns_rates_of_change(cleaner_output):
    _, _, roc_points = cleaner_output
    assert len(roc_points) > 0
    assert {"rate_time", "eez_territory"} <= set(roc_points.columns)


@needs_grid
def test_cleaner_runs_without_model(mosaics):
    _, coastlines, _ = Cleaner(model_file=None).process(mosaics)
    assert len(coastlines) > 0


@needs_grid
def test_cleaner_raises_when_no_coastline(dask_client, mosaics):
    # The middle of the tile is open ocean
    ocean = [
        mosaic.isel(x=slice(1000, 1100), y=slice(1500, 1600)) for mosaic in mosaics
    ]
    with pytest.raises(NoOutputError):
        Cleaner(model_file=CLEANER_MODEL_FILE).process(ocean)

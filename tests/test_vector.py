from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rioxarray as rx
import shapely
import xarray as xr
from coastlines.vector import points_on_line as dea_points_on_line
from dask.distributed import Client
from dep_tools.task import NoOutputError
from fit_model import train
from joblib import dump
from shapely.geometry import LineString, MultiLineString, Point, box

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.config import VECTOR_DATASET_ID
from dep_coastlines.grid import grid_is_built
from dep_coastlines.io import MultiyearMosaicLoader
from dep_coastlines.vector import (
    Cleaner,
    _check_areas_to_exclude,
    add_attributes,
    calculate_rates_of_change,
    calculate_roc_stats,
    flag_areas_to_exclude,
    join_regions,
    points_on_line,
)

# A small island in the northwest corner of the test tile (see conftest.py).
# The window is in pixels of the tile's 30 m grid and in its CRS (EPSG:32660).
# A sample of real training data, shared with the cloud model tests
CLOUD_MODEL_TRAINING_DATA = (
    Path(__file__).parent / "fixtures" / "cloud_model_training_data.csv"
)
PIXEL_WINDOW = dict(x=slice(0, 350), y=slice(0, 600))
WINDOW_BOUNDS = (561_570, -2_060_910, 572_070, -2_042_910)

# Released outputs of the whole pipeline, used as realistic inputs to the
# rates of change functions.
EXISTING_VECTOR_VERSION = "0.8.4dev4"
EXISTING_VECTOR_YEARS = "1999/2025"


# Fixtures
@pytest.fixture(scope="module")
def existing_output_url(tile_area) -> str:
    itempath = coastlineItemPath(
        VECTOR_DATASET_ID, EXISTING_VECTOR_VERSION, time=EXISTING_VECTOR_YEARS
    )
    return itempath.path(tile_area.index[0], ext="", absolute=True)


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


def test_points_on_line_matches_dea(existing_coastlines):
    """The faster points_on_line gives the same points as DEA Coastlines'."""
    lines = existing_coastlines.set_index("year")
    year = lines.index.max()

    points = points_on_line(lines, year, distance=30)
    expected = dea_points_on_line(lines, year, distance=30)

    assert len(points) == len(expected) > 100
    assert points.distance(expected.geometry).max() < 1e-6
    assert points.crs == lines.crs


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
        (dict(missing_years=5), "good"),
        (dict(missing_years=6), "insufficient observations"),
        (dict(angle_std=45, missing_years=6), "insufficient observations"),
    ],
)
def test_roc_stats_certainty(point, expected_certainty):
    # Twenty years of data, of which 15 must be valid
    years = range(2000, 2020)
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


# flag_areas_to_exclude
@pytest.fixture(scope="module")
def areas_to_exclude() -> gpd.GeoDataFrame:
    return gpd.read_file(Path(__file__).parents[1] / "data" / "areas_to_exclude.gpkg")


@pytest.fixture(scope="module")
def lava_area(areas_to_exclude) -> gpd.GeoDataFrame:
    # A real lava flow area on Savai'i, Samoa
    return areas_to_exclude.loc[areas_to_exclude.reason == "lava"].iloc[[0]]


@pytest.fixture(scope="module")
def inside_and_outside(lava_area) -> tuple[Point, Point]:
    # A point inside the lava area, and one 1 km east of it
    inside = lava_area.representative_point().iloc[0]
    _, _, max_x, _ = lava_area.total_bounds
    return inside, Point(max_x + 1_000, inside.y)


def test_flag_areas_to_exclude_flags_points_inside(lava_area, inside_and_outside):
    points = gpd.GeoDataFrame(
        dict(certainty=["good", "good"]),
        geometry=list(inside_and_outside),
        index=pd.Index(["in", "out"], name="uid"),
        crs=lava_area.crs,
    )
    output = flag_areas_to_exclude(points)
    assert output.index.name == "uid"
    assert output.certainty.to_dict() == {"in": "lava", "out": "good"}


def test_flag_areas_to_exclude_splits_lines_at_area_edge(lava_area, inside_and_outside):
    line = LineString(inside_and_outside)
    coastlines = gpd.GeoDataFrame(
        dict(certainty=["good"]),
        geometry=[line],
        index=pd.Index(["2020"], name="year"),
        crs=lava_area.crs,
    )
    output = flag_areas_to_exclude(coastlines)
    assert output.index.name == "year"
    assert set(output.certainty) == {"lava", "good"}
    assert output.length.sum() == pytest.approx(line.length)
    flagged = output.loc[output.certainty == "lava"]
    assert flagged.within(lava_area.geometry.iloc[0].buffer(1)).all()


def test_flag_areas_to_exclude_ignores_features_far_away(existing_roc_points):
    # The test tile in Fiji has no areas to exclude
    points = existing_roc_points.set_index("uid").assign(certainty="good")
    output = flag_areas_to_exclude(points.copy())
    assert output.equals(points)


def test_flag_areas_to_exclude_returns_empty_input(existing_roc_points):
    empty = existing_roc_points.iloc[0:0]
    assert flag_areas_to_exclude(empty).empty


@pytest.mark.parametrize(
    "reasons, offset",
    [
        # A missing reason
        (["lava", None], 10_000),
        # Two areas overlapping
        (["lava", "inland"], 500),
        # Two areas sharing an edge
        (["lava", "inland"], 1_000),
    ],
)
def test_check_areas_to_exclude_rejects_bad_areas(reasons, offset):
    areas = gpd.GeoDataFrame(
        dict(reason=reasons),
        geometry=[box(0, 0, 1_000, 1_000), box(offset, 0, offset + 1_000, 1_000)],
        crs=3832,
    )
    with pytest.raises(ValueError):
        _check_areas_to_exclude(areas)


def test_check_areas_to_exclude_accepts_the_areas_file(areas_to_exclude):
    _check_areas_to_exclude(areas_to_exclude)


# Cleaner
@pytest.fixture(scope="module")
def cleaner_model_file(tmp_path_factory):
    # Fitted from a sample of real training data, so no saved model is needed
    model_file = tmp_path_factory.mktemp("cloud_model") / "cloud_model.joblib"
    dump(train(pd.read_csv(CLOUD_MODEL_TRAINING_DATA)), model_file)
    return model_file


@pytest.fixture(scope="module")
def tile_mosaics(tile_area, existing_mosaic_version) -> list[xr.Dataset]:
    # The analysis grid's AOI raster is needed to find land, and is only
    # available once built for the current grid version.
    if not grid_is_built():
        pytest.skip("the analysis grid is not built on S3")
    loader = MultiyearMosaicLoader(2019, 2023, version=existing_mosaic_version)
    output = loader.load(tile_area)
    assert isinstance(output, list)
    return output


@pytest.fixture(scope="module")
def mosaics(tile_mosaics) -> list[xr.Dataset]:
    # Loaded once, since more than one test processes them
    return [mosaic.isel(PIXEL_WINDOW).compute() for mosaic in tile_mosaics]


@pytest.fixture(scope="module")
def dask_client():
    # The cloud model predicts using a Dask client
    with Client(processes=False) as client:
        yield client


@pytest.fixture(scope="module")
def cleaner_output(dask_client, mosaics, cleaner_model_file):
    return Cleaner(model_file=cleaner_model_file).process(mosaics)


def test_cleaner_returns_water_index_for_each_year(cleaner_output, mosaics):
    water_index, _, _ = cleaner_output
    assert list(water_index.data_vars) == list(mosaics[0].year.values)
    assert water_index.rio.crs == mosaics[0].rio.crs


def test_cleaner_returns_coastlines_for_each_year(cleaner_output, mosaics):
    _, coastlines, _ = cleaner_output
    assert set(coastlines.index.astype(str)) == set(mosaics[0].year.values)
    assert {"certainty", "eez_territory"} <= set(coastlines.columns)


def test_cleaner_returns_rates_of_change(cleaner_output):
    _, _, roc_points = cleaner_output
    assert len(roc_points) > 0
    assert {"rate_time", "eez_territory"} <= set(roc_points.columns)


def test_cleaner_explains_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="fit_model.py"):
        Cleaner(model_file=tmp_path / "missing.joblib")


def test_cleaner_runs_without_model(mosaics):
    _, coastlines, _ = Cleaner(model_file=None).process(mosaics)
    assert len(coastlines) > 0


def test_cleaner_raises_when_no_coastline(
    dask_client, tile_mosaics, cleaner_model_file
):
    # Open ocean near the top of the tile, water in every year. Most of the
    # tile is empty (outside the coastal area of interest).
    ocean_window = dict(x=slice(217, 317), y=slice(32, 132))
    ocean = [mosaic.isel(ocean_window) for mosaic in tile_mosaics]
    assert ocean[0].twndwi.notnull().any()
    with pytest.raises(NoOutputError):
        Cleaner(model_file=cleaner_model_file).process(ocean)


def _lines(*geometries) -> gpd.GeoDataFrame:
    """Shorelines for 2020, in a metre CRS."""
    return gpd.GeoDataFrame(
        dict(certainty="good"),
        geometry=list(geometries),
        index=pd.Index([2020] * len(geometries), name="year"),
        crs=3832,
    )


def _regions(**boxes) -> gpd.GeoDataFrame:
    """Regions named by side, each a box from x to x + 100 m."""
    return gpd.GeoDataFrame(
        dict(side=list(boxes)),
        geometry=[box(x, -50, x + 100, 50) for x in boxes.values()],
        crs=3832,
    )


def test_join_regions_splits_lines_into_one_feature_per_value():
    lines = _lines(LineString([(0, 0), (400, 0)]))
    regions = gpd.GeoDataFrame(
        dict(side=["lagoon", "lagoon"]),
        geometry=[box(50, -50, 150, 50), box(250, -50, 350, 50)],
        crs=3832,
    )

    joined = join_regions(lines, regions, "side")

    lengths = dict(zip(joined.side.fillna("none"), joined.length))
    assert lengths == pytest.approx(dict(lagoon=200, none=200))
    assert (joined.geom_type == "MultiLineString").all()
    assert (joined.index == 2020).all() and joined.index.dtype == lines.index.dtype
    assert (joined.certainty == "good").all() and joined.crs == lines.crs


def test_join_regions_joins_parts_that_meet():
    """Pieces cut from one line that meet end to end become one part again.
    Unjoined, atoll shorelines held ten times as many parts as in 0.7.0.55."""
    lines = _lines(
        MultiLineString(
            [[(0, 0), (100, 0)], [(100, 0), (200, 0)], [(300, 0), (400, 0)]]
        )
    )

    joined = join_regions(lines, _regions(lagoon=1_000), "side")

    assert len(joined) == 1
    assert shapely.get_num_geometries(joined.geometry.iloc[0]) == 2
    assert joined.length.iloc[0] == pytest.approx(300)


def test_join_regions_keeps_overlapping_lines():
    """The same stretch twice in one feature stays twice. geopandas' overlay
    merged it, losing 0.8% of the length of Kiribati's shorelines."""
    lines = _lines(
        MultiLineString(
            [[(0, 0), (200, 0)], [(100, 0), (200, 0)], [(200, 0), (300, 0)]]
        )
    )

    joined = join_regions(lines, _regions(lagoon=50), "side")

    assert joined.length.sum() == pytest.approx(lines.length.sum())


def test_join_regions_drops_parts_of_zero_length():
    """Joining can't keep a part of zero length, and a feature with only
    such parts would otherwise break the rebuild of the features after it."""
    lines = _lines(
        LineString([(0, 0), (100, 0)]),
        LineString([(150, 0), (150, 0)]),
        LineString([(200, 0), (300, 0)]),
    )

    joined = join_regions(lines, _regions(lagoon=1_000), "side")

    assert joined.length.to_numpy() == pytest.approx([100, 100])


def test_join_regions_ignores_regions_lines_only_touch():
    """A line that only touches a region at a point stays outside it."""
    lines = _lines(LineString([(100, 50), (100, 200)]))

    joined = join_regions(lines, _regions(lagoon=0), "side")

    assert len(joined) == 1 and pd.isna(joined.side.iloc[0])
    assert joined.length.iloc[0] == pytest.approx(150)

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, MultiLineString, Point, box

from dep_coastlines.certainty import (
    _check_areas_to_exclude,
    flag_areas_to_exclude,
    split_lines_by_region,
)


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


# split_lines_by_region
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


def test_split_lines_by_region_splits_lines_into_one_feature_per_value():
    lines = _lines(LineString([(0, 0), (400, 0)]))
    regions = gpd.GeoDataFrame(
        dict(side=["lagoon", "lagoon"]),
        geometry=[box(50, -50, 150, 50), box(250, -50, 350, 50)],
        crs=3832,
    )

    split = split_lines_by_region(lines, regions, "side")

    lengths = dict(zip(split.side.fillna("none"), split.length))
    assert lengths == pytest.approx(dict(lagoon=200, none=200))
    assert (split.geom_type == "MultiLineString").all()
    assert (split.index == 2020).all() and split.index.dtype == lines.index.dtype
    assert (split.certainty == "good").all() and split.crs == lines.crs


def test_split_lines_by_region_joins_parts_that_meet():
    """Pieces cut from one line that meet end to end become one part again.
    Unjoined, atoll shorelines held ten times as many parts as in 0.7.0.55."""
    lines = _lines(
        MultiLineString(
            [[(0, 0), (100, 0)], [(100, 0), (200, 0)], [(300, 0), (400, 0)]]
        )
    )

    split = split_lines_by_region(lines, _regions(lagoon=1_000), "side")

    assert len(split) == 1
    assert shapely.get_num_geometries(split.geometry.iloc[0]) == 2
    assert split.length.iloc[0] == pytest.approx(300)


def test_split_lines_by_region_keeps_overlapping_lines():
    """The same stretch twice in one feature stays twice. geopandas' overlay
    merged it, losing 0.8% of the length of Kiribati's shorelines."""
    lines = _lines(
        MultiLineString(
            [[(0, 0), (200, 0)], [(100, 0), (200, 0)], [(200, 0), (300, 0)]]
        )
    )

    split = split_lines_by_region(lines, _regions(lagoon=50), "side")

    assert split.length.sum() == pytest.approx(lines.length.sum())


def test_split_lines_by_region_drops_parts_of_zero_length():
    """Joining can't keep a part of zero length, and a feature with only
    such parts would otherwise break the rebuild of the features after it."""
    lines = _lines(
        LineString([(0, 0), (100, 0)]),
        LineString([(150, 0), (150, 0)]),
        LineString([(200, 0), (300, 0)]),
    )

    split = split_lines_by_region(lines, _regions(lagoon=1_000), "side")

    assert split.length.to_numpy() == pytest.approx([100, 100])


def test_split_lines_by_region_ignores_regions_lines_only_touch():
    """A line that only touches a region at a point stays outside it."""
    lines = _lines(LineString([(100, 50), (100, 200)]))

    split = split_lines_by_region(lines, _regions(lagoon=0), "side")

    assert len(split) == 1 and pd.isna(split.side.iloc[0])
    assert split.length.iloc[0] == pytest.approx(150)

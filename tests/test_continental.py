import geopandas as gpd
import pytest
import shapely
from continental import shift_line_longitudes
from dep_tools.utils import shift_negative_longitudes
from pystac import Item

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.config import (
    HTTPS_PREFIX,
    VECTOR_DATASET_ID,
    VECTOR_DATETIME,
)
from dep_coastlines.grid import grid_is_built


def test_shift_line_longitudes_skips_empty_parts():
    """dep_tools raised EmptyPartError on a line across the antimeridian with
    an empty part, which stopped the continental run after 10 hours."""
    line = shapely.from_wkt(
        "MULTILINESTRING ((179 0, 179.5 1), EMPTY, (-179.5 0, -179 1))"
    )

    shifted = shift_line_longitudes(line)

    expected = shapely.from_wkt(
        "MULTILINESTRING ((179 0, 179.5 1), (-179.5 0, -179 1))"
    )
    assert shifted.equals(expected)


def test_shift_line_longitudes_leaves_other_lines_alone():
    near_antimeridian = shapely.from_wkt("LINESTRING (170 0, 175 1)")
    multi = shapely.from_wkt("MULTILINESTRING ((10 0, 11 1), (12 0, 13 1))")

    assert shift_line_longitudes(near_antimeridian).equals(near_antimeridian)
    assert shift_line_longitudes(multi).equals(multi)


def test_shift_line_longitudes_keeps_points():
    point = shapely.Point(179.5, 1)

    assert shift_line_longitudes(point).equals(point)


def test_shift_line_longitudes_matches_dep_tools_without_empty_parts():
    """Tile 66,21 has shorelines that cross the antimeridian. Without empty
    parts, the result is the same as before."""
    if not grid_is_built():
        pytest.skip("the analysis grid is not built on S3")
    # A version whose coastlines are on S3; VECTOR_VERSION may not be run yet
    itempath = coastlineItemPath(VECTOR_DATASET_ID, "0.9.0", VECTOR_DATETIME)
    # dep_tools types the tile id as a 1-tuple
    tile_path = itempath.stac_path((66, 21))  # pyright: ignore[reportArgumentType]
    item = Item.from_file(f"{HTTPS_PREFIX}/{tile_path}")
    shorelines = gpd.read_file(item.assets["coastlines"].href).to_crs(4326)
    width = shorelines.geometry.bounds.maxx - shorelines.geometry.bounds.minx
    assert (width >= 180).any()

    shifted = shorelines.geometry.apply(shift_line_longitudes)

    expected = shorelines.geometry.apply(shift_negative_longitudes)
    assert shifted.geom_equals_exact(expected, tolerance=0).all()

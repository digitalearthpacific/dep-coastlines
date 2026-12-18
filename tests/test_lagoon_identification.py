from pathlib import Path
from typing import cast

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.geom import Geometry
from odc.geo.xr import xr_zeros
from rasterio.features import rasterize
from shapely.geometry import LineString, Point

from dep_coastlines import lagoon_identification
from dep_coastlines.grid import grid_is_built
from dep_coastlines.lagoon_identification import (
    OCEAN_MARGIN_M,
    PIXEL_M,
    _choose_side,
    _fill_ambiguous,
    _join_pieces,
    _median_water_index,
    _side_zones,
    _tile_item,
    download_mcrmp,
    flag_lagoon_shorelines,
    flag_lagoon_side,
    label_atoll,
    load_atolls,
    load_water_index,
)

ATAFU = "Tokelau-3/tokelau_atafu_2020"
# UTM zone of Tokelau
UTM = 32701


@pytest.fixture(scope="module")
def mcrmp_dir(tmp_path_factory) -> Path:
    """Tokelau (3 atolls) and Clipperton (outside the grid), downloaded from
    MCRMP."""
    output_dir = tmp_path_factory.mktemp("mcrmp")
    download_mcrmp(output_dir, ["Tokelau", "France (Clipperton)"])
    return output_dir


@pytest.fixture(scope="module")
def atolls(mcrmp_dir) -> gpd.GeoDataFrame:
    return load_atolls(mcrmp_dir)


@pytest.fixture(scope="module")
def atafu(atolls) -> gpd.GeoSeries:
    """Atafu's parts, indexed by part, in UTM."""
    return atolls.loc[atolls.atoll == ATAFU].set_index("part").geometry.to_crs(UTM)


@pytest.fixture(scope="module")
def atafu_water_index(atafu) -> xr.Dataset:
    """A water index that is land on Atafu's islets and water everywhere else,
    for two years. Coastline water indices aren't public yet."""
    bounds = atafu.loc["outline"].buffer(OCEAN_MARGIN_M + PIXEL_M).bounds
    geobox = GeoBox.from_bbox(bounds, crs=UTM, resolution=PIXEL_M)
    land = np.asarray(
        rasterize(
            [atafu.loc["islets"]], out_shape=geobox.shape, transform=geobox.affine
        ),
        dtype=bool,
    )
    year = xr_zeros(geobox, dtype="float32") + np.where(land, -0.5, 0.5)
    return xr.Dataset({"water_index.1": year, "water_index.2": year})


@pytest.fixture(scope="module")
def islet_shore_points(atafu) -> gpd.GeoSeries:
    """Points every 30 m around Atafu's islets."""
    rings = shapely.get_parts(shapely.boundary(atafu.loc["islets"]))
    return gpd.GeoSeries(
        [
            point
            for ring in rings
            for point in shapely.line_interpolate_point(
                ring, np.arange(0, ring.length, 30)
            )
        ],
        crs=UTM,
    )


@pytest.fixture(scope="module")
def atafu_sides(islet_shore_points, atafu, atafu_water_index) -> np.ndarray:
    return label_atoll(islet_shore_points, atafu, atafu_water_index)


def test_download_mcrmp_unpacks_one_folder_per_country(mcrmp_dir):
    assert sorted(path.name for path in mcrmp_dir.iterdir()) == [
        "France (Clipperton)-1",
        "Tokelau-3",
    ]


def test_download_mcrmp_skips_countries_on_disk(mcrmp_dir):
    before = sorted(mcrmp_dir.rglob("*"))
    download_mcrmp(mcrmp_dir, ["Tokelau"])
    assert sorted(mcrmp_dir.rglob("*")) == before


def test_download_mcrmp_rejects_unknown_countries(tmp_path):
    with pytest.raises(ValueError, match="Atlantis"):
        download_mcrmp(tmp_path, ["Atlantis"])
    assert not any(tmp_path.iterdir())


def test_load_atolls_gives_every_part_of_each_atoll(atolls):
    parts = atolls.loc[atolls.atoll.str.startswith("Tokelau")]
    assert parts.groupby("atoll").part.apply(sorted).to_dict() == {
        f"Tokelau-3/tokelau_{name}_2020": ["forereef", "islets", "lagoon", "outline"]
        for name in ["atafu", "fakaofo", "nukunonu"]
    }


def test_load_atolls_needs_a_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_mcrmp"):
        load_atolls(tmp_path)


def test_label_atoll_labels_clear_cases(atafu_sides, islet_shore_points, atafu):
    # Clear cases only: on the 3 largest islets, near the lagoon and away from
    # the reef edge, or the reverse. Small islets and islet ends can face both.
    islets = gpd.GeoSeries(shapely.get_parts(atafu.loc["islets"]), crs=UTM)
    largest = islets.loc[islets.area.nlargest(3).index].union_all().buffer(1)
    on_largest = islet_shore_points.within(largest).to_numpy()
    to_lagoon = islet_shore_points.distance(atafu.loc["lagoon"]).to_numpy()
    to_reef_edge = islet_shore_points.distance(atafu.loc["outline"].exterior)
    to_reef_edge = to_reef_edge.to_numpy()
    lagoon = on_largest & (to_lagoon < 150) & (to_reef_edge > 250)
    ocean = on_largest & (to_reef_edge < 250) & (to_lagoon > 250)
    assert lagoon.sum() > 100 and ocean.sum() > 100
    assert (atafu_sides[lagoon] == "lagoon").mean() > 0.95
    assert (atafu_sides[ocean] == "ocean").mean() > 0.95


def test_label_atoll_leaves_few_ambiguous(atafu_sides):
    assert set(atafu_sides) <= {"lagoon", "ocean", "ambiguous"}
    assert (atafu_sides == "ambiguous").mean() < 0.02


def test_load_water_index_is_none_outside_the_grid(atolls):
    if not grid_is_built():
        pytest.skip("the analysis grid is not built on S3")
    clipperton = atolls.loc[atolls.atoll.str.contains("Clipperton")]
    assert load_water_index(clipperton.set_index("part").geometry) is None


def test_median_water_index_takes_tiles_with_different_years():
    """Tile 27,50 has a band for each of 27 years and tile 27,51, which it
    overlaps, has 26 (no 2003). Loading both in one go asked 27,51 for a 27th
    band."""
    if not grid_is_built():
        pytest.skip("the analysis grid is not built on S3")
    # The tile with more years first, as that order failed
    more_years, fewer_years = _tile_item((27, 50)), _tile_item((27, 51))
    assert more_years is not None and fewer_years is not None
    items = [more_years, fewer_years]
    band_counts = [
        len(item.assets["water_index"].extra_fields["raster:bands"]) for item in items
    ]
    assert band_counts == [27, 26]
    # Around the water index of 27,51, which is inside 27,50
    crs = "EPSG:32655"
    area = Geometry(shapely.box(468000, 892400, 472500, 895800), crs=crs)

    water_index = _median_water_index(items, area, crs)

    assert list(water_index.data_vars) == [item.id for item in items]
    geobox = water_index.odc.geobox
    assert geobox is not None and geobox.resolution.x == PIXEL_M
    assert water_index[fewer_years.id].notnull().any()


@pytest.fixture
def islet_water_index(monkeypatch, atafu_water_index):
    """Use the islet water index for every atoll, since coastline water
    indices aren't public yet."""
    monkeypatch.setattr(
        lagoon_identification, "load_water_index", lambda parts: atafu_water_index
    )


@pytest.fixture(scope="module")
def roc_points(islet_shore_points) -> gpd.GeoDataFrame:
    """Rates of change points around Atafu, plus one far from any atoll, all
    with a repeated uid."""
    geometry = pd.concat(
        [islet_shore_points, gpd.GeoSeries([Point(0, 0)], crs=UTM)],
        ignore_index=True,
    ).to_crs(3832)
    return gpd.GeoDataFrame(
        dict(certainty="good"),
        geometry=geometry.to_numpy(),
        index=pd.Index(["same"] * len(geometry), name="uid"),
        crs=3832,
    )


def test_flag_lagoon_side_labels_and_sets_certainty(
    islet_water_index, roc_points, atolls, atafu_sides
):
    # One test, since each call labels every Atafu point again
    flagged = flag_lagoon_side(roc_points, atolls)
    assert flagged.index.equals(roc_points.index)
    assert (flagged.side.iloc[:-1].to_numpy() == atafu_sides).all()
    assert pd.isna(flagged.side.iloc[-1])
    expected = flagged.side.map(lagoon_identification.SIDE_CERTAINTY)
    assert (flagged.certainty == expected.fillna("good")).all()


def test_flag_lagoon_side_warns_without_water_index(monkeypatch, roc_points, atolls):
    monkeypatch.setattr(lagoon_identification, "load_water_index", lambda parts: None)
    with pytest.warns(UserWarning, match="atafu"):
        flagged = flag_lagoon_side(roc_points, atolls)
    assert flagged.side.isna().all()
    assert (flagged.certainty == "good").all()


@pytest.fixture
def straight_coast() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Points every 30 m along 600 m of coast, lagoon side on the left half,
    and one shoreline along them for 2020 with a stale side."""
    points = gpd.GeoDataFrame(
        dict(side=["lagoon"] * 10 + ["ocean"] * 10, certainty="good"),
        geometry=[Point(x, 0) for x in range(15, 600, 30)],
        crs=UTM,
    )
    shorelines = gpd.GeoDataFrame(
        dict(certainty=["good"], side=["ocean"]),
        geometry=[LineString([(0, 10), (600, 10)])],
        index=pd.Index(np.array([2020], dtype="int32"), name="year"),
        crs=UTM,
    )
    return points, shorelines


def test_flag_lagoon_shorelines_splits_where_the_side_changes(straight_coast):
    points, shorelines = straight_coast
    flagged = flag_lagoon_shorelines(shorelines, points)
    lengths = dict(zip(flagged.side, flagged.length))
    assert lengths == pytest.approx(dict(lagoon=300, ocean=300))
    assert dict(zip(flagged.side, flagged.certainty)) == dict(
        lagoon="lagoon side", ocean="good"
    )
    assert flagged.index.name == "year" and flagged.index.dtype == "int32"


def test_side_zones_keeps_separate_areas_apart(straight_coast):
    """Zones far apart stay separate shapes, so the overlay with shorelines
    can skip zones that are nowhere near a line. One shape per side spanning
    the Pacific made flagging shorelines take hours."""
    points, _ = straight_coast
    far_away = points.set_geometry(points.translate(yoff=10_000))
    both = gpd.GeoDataFrame(pd.concat([points, far_away]), crs=points.crs)

    zones = _side_zones(both)

    assert sorted(zones.side) == ["lagoon", "lagoon", "ocean", "ocean"]
    assert (zones.geom_type == "Polygon").all()


def test_flag_lagoon_shorelines_gives_one_line_per_side(straight_coast):
    """A line through separate zones of the same side stays one line per side.
    One piece per zone made 2 million shorelines, too many for tippecanoe."""
    points, shorelines = straight_coast
    far_away = points.set_geometry(points.translate(yoff=10_000))
    both = gpd.GeoDataFrame(pd.concat([points, far_away]), crs=points.crs)
    two_coasts = shapely.MultiLineString(
        [shorelines.geometry.iloc[0], shorelines.translate(yoff=10_000).iloc[0]]
    )

    flagged = flag_lagoon_shorelines(shorelines.set_geometry([two_coasts]), both)

    assert sorted(flagged.side) == ["lagoon", "ocean"]
    assert flagged.length.to_numpy() == pytest.approx([600, 600])
    assert (flagged.index == 2020).all() and flagged.index.dtype == "int32"


def test_join_pieces_joins_parts_that_meet():
    """Pieces cut from one line that meet end to end become one part again.
    Unjoined, atoll shorelines held ten times as many parts as in 0.7.0.55."""
    pieces = gpd.GeoDataFrame(
        dict(
            year=[2020, 2020, 2020],
            side=["ocean", "ocean", "ocean"],
            geometry=[
                LineString([(0, 0), (100, 0)]),
                LineString([(100, 0), (200, 0)]),
                # Doesn't meet the others
                LineString([(300, 0), (400, 0)]),
            ],
        ),
        crs=UTM,
    ).set_index("year")

    joined = _join_pieces(cast(gpd.GeoDataFrame, pieces), ["side"])

    assert len(joined) == 1
    assert shapely.get_num_geometries(joined.geometry.iloc[0]) == 2
    assert joined.geom_type.iloc[0] == "MultiLineString"
    assert joined.length.iloc[0] == pytest.approx(300)
    assert joined.index.name == "year" and joined.index[0] == 2020


def test_flag_lagoon_shorelines_leaves_lines_far_from_points(straight_coast):
    points, shorelines = straight_coast
    far = shorelines.translate(yoff=10_000)
    flagged = flag_lagoon_shorelines(shorelines.set_geometry(far), points)
    assert len(flagged) == 1
    assert pd.isna(flagged.side.iloc[0]) and flagged.certainty.iloc[0] == "good"


def test_flag_lagoon_shorelines_returns_input_without_labels(straight_coast):
    points, shorelines = straight_coast
    unlabelled = points.assign(side=None)
    assert flag_lagoon_shorelines(shorelines, unlabelled) is shorelines


def _paths(**columns) -> pd.DataFrame:
    defaults = dict(path_m=1000.0, turn_deg=0.0, crosses_other=False, through_gap=False)
    return pd.DataFrame([{**defaults, **columns}])


@pytest.mark.parametrize(
    "lagoon, ocean, starts_in_gap, expected",
    [
        # Crossing the other water beats everything else
        (_paths(path_m=10.0), _paths(crosses_other=True), False, "lagoon"),
        (_paths(crosses_other=True, path_m=10.0), _paths(), False, "ocean"),
        # Going through a gap beats turning and length
        (_paths(path_m=10.0, turn_deg=90.0), _paths(through_gap=True), False, "lagoon"),
        # ...unless the point is on a gap's shore
        (_paths(path_m=10.0), _paths(through_gap=True), True, "lagoon"),
        (_paths(), _paths(through_gap=True, path_m=10.0), True, "ocean"),
        # Turning more than the threshold beats length
        (_paths(path_m=10.0, turn_deg=90.0), _paths(), False, "ocean"),
        (_paths(path_m=10.0, turn_deg=20.0), _paths(), False, "lagoon"),
        # A missing path never wins
        (_paths(path_m=np.inf, turn_deg=np.inf), _paths(), False, "ocean"),
        (
            _paths(path_m=np.inf, turn_deg=np.inf),
            _paths(path_m=np.inf, turn_deg=np.inf),
            False,
            "ambiguous",
        ),
        (_paths(), _paths(), False, "ambiguous"),
    ],
)
def test_choose_side(lagoon, ocean, starts_in_gap, expected):
    assert _choose_side(lagoon, ocean, np.array([starts_in_gap]))[0] == expected


@pytest.mark.parametrize(
    "sides, expected",
    [
        # Two agreeing neighbours within FILL_M
        (["ocean", "ambiguous", "ocean"], ["ocean", "ocean", "ocean"]),
        # Neighbours disagree
        (["ocean", "ambiguous", "lagoon"], ["ocean", "ambiguous", "lagoon"]),
        # Only one labelled neighbour
        (["ambiguous", "ambiguous", "ocean"], ["ambiguous", "ambiguous", "ocean"]),
    ],
)
def test_fill_ambiguous(sides, expected):
    points = gpd.GeoSeries([Point(x, 0) for x in (0, 30, 60)], crs=UTM)
    assert list(_fill_ambiguous(points, np.array(sides, dtype=object))) == expected

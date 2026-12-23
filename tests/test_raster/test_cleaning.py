from typing import cast

import geopandas as gpd
import numpy as np
import xarray as xr
from shapely.geometry import box

from dep_coastlines.raster.cleaning import (
    fill_with_nearby_dates,
    load_land_additions,
    map_inland_water,
    remove_disconnected_land,
    smooth_gaussian,
)


def test_smooth_gaussian_basic():
    """Test that a simple 3x3 array is smoothed without errors."""
    data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
    da = xr.DataArray(
        data,
        dims=("y", "x"),
        coords={
            "y": np.arange(3),
            "x": np.arange(3),
        },
    )
    result = smooth_gaussian(da)

    # Result should be same shape
    assert result.shape == da.shape
    # Values should be float
    assert np.issubdtype(result.dtype, np.floating)
    # Smoothing should change values
    assert not np.allclose(result, da)


def test_smooth_gaussian_nan_handling():
    """Test that NaNs are handled correctly."""
    data = np.array([[1, np.nan, 3], [4, 5, 6], [7, 8, 9]], dtype=float)
    da = xr.DataArray(
        data,
        dims=("y", "x"),
        coords={
            "y": np.arange(3),
            "x": np.arange(3),
        },
    )
    result = smooth_gaussian(da)

    # Output should have same shape
    assert result.shape == da.shape
    # Output should not be NaN
    assert not np.isnan(result[1, 1])


def test_smooth_gaussian_sigma_effect():
    """Test that sigma affects smoothing."""
    data = np.random.rand(5, 5)
    da = xr.DataArray(
        data,
        dims=("y", "x"),
        coords={
            "y": np.arange(5),
            "x": np.arange(5),
        },
    )

    result_low_sigma = smooth_gaussian(da, sigma=0.1)
    result_high_sigma = smooth_gaussian(da, sigma=1.0)

    # Higher sigma should produce more smoothed (less variance) output
    assert np.var(result_high_sigma) < np.var(result_low_sigma)


def test_smooth_gaussian_constant_array():
    """Smoothing a constant array should return the same value."""
    data = np.ones((3, 3))
    da = xr.DataArray(
        data,
        dims=("y", "x"),
        coords={
            "y": np.arange(3),
            "x": np.arange(3),
        },
    )
    result = smooth_gaussian(da)

    assert result[1, 1] == 1


def test_remove_disconnected_land_basic():
    da = (
        xr.DataArray(
            np.ones((3, 3)),
            dims=("y", "x"),
            coords={
                "y": np.arange(3),
                "x": np.arange(3),
            },
        )
        == 1
    )
    result = remove_disconnected_land(da, da)

    assert result.shape == da.shape
    assert np.issubdtype(result.dtype, bool)
    assert isinstance(result, xr.DataArray)


def test_remove_disconnected_land():
    certain_land = np.array(
        [
            [1, 1, 1, 0, 0],
            [1, 1, 1, 0, 0],
            [1, 0, 0, 0, 0],
            [1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )
    certain_land_da = (
        xr.DataArray(
            certain_land,
            dims=("y", "x"),
            coords={
                "y": np.arange(5),
                "x": np.arange(5),
            },
        )
        == 1
    )

    candidate_land = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 0, 1, 1],
            [0, 0, 0, 1, 1],
        ]
    )

    candidate_land_da = (
        xr.DataArray(
            candidate_land,
            dims=("y", "x"),
            coords={
                "y": np.arange(5),
                "x": np.arange(5),
            },
        )
        == 1
    )

    presumed_result = np.array(
        [
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ]
    )

    expected_result_da = (
        xr.DataArray(
            presumed_result,
            dims=("y", "x"),
            coords={
                "y": np.arange(5),
                "x": np.arange(5),
            },
        )
        == 1
    )

    result = remove_disconnected_land(certain_land_da, candidate_land_da)
    xr.testing.assert_equal(result, expected_result_da)


def _nearby_dates_input() -> xr.DataArray:
    """Rows are pixels, columns are the years 2001 to 2005."""
    nan = float("nan")
    return xr.DataArray(
        np.array(
            [
                [nan, 1, nan, 5, nan],
                [3, nan, nan, nan, nan],
                [nan, nan, 7, nan, nan],
            ]
        ),
        dims=("z", "year"),
        coords=dict(z=np.arange(3), year=[str(y) for y in range(2001, 2006)]),
    )


def test_fill_with_nearby_dates_dataarray():
    """Gaps take the earlier neighbour first, and values move one year at most."""
    nan = float("nan")
    data = _nearby_dates_input()
    expected_output = data.copy(
        data=np.array(
            [
                [1, 1, 1, 5, 5],
                [3, 3, nan, nan, nan],
                [nan, 7, 7, 7, nan],
            ]
        )
    )

    result = fill_with_nearby_dates(data).transpose(*data.dims)
    xr.testing.assert_equal(result, expected_output)


def test_fill_with_nearby_dates_dataset():
    """Each variable of a Dataset is filled as a DataArray would be."""
    data = _nearby_dates_input()
    dataset = xr.Dataset(dict(first=data, second=data * 2))

    result = fill_with_nearby_dates(dataset).transpose(*data.dims)

    expected = fill_with_nearby_dates(data).transpose(*data.dims)
    assert isinstance(expected, xr.DataArray)
    xr.testing.assert_equal(result["first"], expected.rename("first"))
    xr.testing.assert_equal(result["second"], (expected * 2).rename("second"))


def _water_index_around(x_center: float, y_center: float) -> xr.DataArray:
    """A small (year, y, x) array in EPSG:3832 with 30 m pixels."""
    offsets = np.arange(-50, 50) * 30.0
    water_index = xr.DataArray(
        np.zeros((2, 100, 100)),
        dims=("year", "y", "x"),
        coords=dict(year=["2020", "2021"], y=y_center - offsets, x=x_center + offsets),
    )
    # rioxarray annotates write_crs as returning either type
    return cast(xr.DataArray, water_index.rio.write_crs(3832))


def test_load_land_additions_without_additions():
    # Jaluit Atoll, where the file has no polygons
    water_index = _water_index_around(2_180_000, 660_000)
    result = load_land_additions(water_index)
    assert result.dims == ("y", "x")
    assert not result.any()


def test_load_land_additions_with_additions():
    # Hunga Tonga-Hunga Ha'apai, where the file has a polygon
    water_index = _water_index_around(3_852_700, -2_322_600)
    result = load_land_additions(water_index)
    xr.testing.assert_equal(result.x, water_index.x)
    xr.testing.assert_equal(result.y, water_index.y)

    # The mask should be True where the polygon is, so it isn't flipped
    assert water_index.rio.crs is not None
    additions = (
        gpd.read_file("data/land_areas_to_add.gpkg")
        .to_crs(water_index.rio.crs)
        .clip(box(*water_index.rio.bounds()))
    )
    inside_point = additions.geometry.iloc[0].representative_point()
    assert result.sel(x=inside_point.x, y=inside_point.y, method="nearest")


def test_map_inland_water_keeps_coastal_water_under_gadm_overhang():
    # Land in columns 0-4, a pond at (5, 2), and a water ring in columns 5-6.
    # GADM is drawn too far out, to column 7. Past the ring, the water index
    # is empty (outside the analysis zone), but the mosaics show water.
    consensus_land = np.zeros(SHAPE, dtype=bool)
    consensus_land[:, :5] = True
    consensus_land[5, 2] = False
    consensus_water = ~consensus_land
    gadm_land = np.zeros(SHAPE, dtype=bool)
    gadm_land[:, :8] = True
    water_index = np.full(SHAPE, np.nan)
    water_index[:, :5] = -1.0
    water_index[5, 2] = 0.5
    water_index[:, 5:7] = 0.3

    inland_water = _map_inland_water(
        consensus_land, consensus_water, gadm_land, water_index
    )

    # The ring connects to the ocean through the empty GADM overhang
    assert not inland_water[:, 5:7].any()
    # The pond doesn't
    assert inland_water[5, 2]


def test_map_inland_water_keeps_lake_cut_off_by_gaps_over_land():
    # GADM land in columns 0-11, with a lake in rows 4-6, columns 5-6. A line
    # of empty pixels (e.g. masked cloud) over land runs from the lake to the
    # ocean, which is empty past column 11.
    gadm_land = np.zeros(SHAPE, dtype=bool)
    gadm_land[:, :12] = True
    consensus_land = gadm_land.copy()
    consensus_land[4:7, 5:7] = False
    consensus_water = ~consensus_land
    water_index = np.full(SHAPE, np.nan)
    water_index[:, :12] = -1.0
    water_index[4:7, 5:7] = 0.5
    water_index[5, 7:12] = np.nan

    inland_water = _map_inland_water(
        consensus_land, consensus_water, gadm_land, water_index
    )

    assert inland_water[4:7, 5:7].all()


def test_map_inland_water_keeps_water_cut_off_by_the_tile_edge():
    # GADM land in columns 0-11, and the ocean past it. Rows 0-4 are past the
    # edge of the tile, so have no data at all. A river patch (rows 5-6,
    # columns 3-4) and a river reach to the ocean (rows 5-6, columns 8-11)
    # both touch that edge, but are separated by land inside the tile.
    gadm_land = np.zeros(SHAPE, dtype=bool)
    gadm_land[:, :12] = True
    water_index = np.full(SHAPE, np.nan)
    water_index[5:, :12] = -1.0
    water_index[5:7, 3:5] = 0.5
    water_index[5:7, 8:12] = 0.5
    # Neither land nor water is known past the tile edge
    consensus_land = water_index < 0
    consensus_water = water_index >= 0

    inland_water = _map_inland_water(
        consensus_land, consensus_water, gadm_land, water_index
    )

    assert inland_water[5:7, 3:5].all()
    assert not inland_water[5:7, 8:12].any()


SHAPE = (12, 20)


def _map_inland_water(*arrays: np.ndarray) -> xr.DataArray:
    """Run map_inland_water on numpy arrays of shape SHAPE."""
    coords = {"y": np.arange(SHAPE[0]), "x": np.arange(SHAPE[1])}
    return map_inland_water(
        *(xr.DataArray(array, dims=("y", "x"), coords=coords) for array in arrays)
    )

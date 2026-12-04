import geopandas as gpd
import pytest
import xarray as xr
from shapely.geometry import LineString

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.config import MOSAIC_DATASET_ID
from dep_coastlines.io import MosaicLoader, MultiyearMosaicLoader, ProjOdcLoader
from dep_coastlines.io.MosaicLoader import _set_year_to_middle_year
from dep_coastlines.io.writers import _schema


@pytest.fixture(scope="module")
def mosaic(tile_area, existing_mosaic_version) -> xr.Dataset:
    itempath = coastlineItemPath(
        MOSAIC_DATASET_ID, existing_mosaic_version, time="2021"
    )
    ds = MosaicLoader(itempath).load(tile_area)
    assert ds is not None
    return ds


@pytest.fixture(scope="module")
def composite_sets(tile_area, existing_mosaic_version) -> list[xr.Dataset]:
    # Out of order, to check they are returned shortest first
    output = MultiyearMosaicLoader(
        2021, 2022, years_per_composite=[3, 1], version=existing_mosaic_version
    ).load(tile_area)
    assert isinstance(output, list)
    return output


def test_mosaic_loader_scales_spectral_bands_only(mosaic):
    pixels = mosaic.isel(x=slice(0, 100), y=slice(0, 100)).compute()
    assert float(pixels.red.max()) < 2
    assert float(pixels["count"].max()) > 2


def test_mosaic_loader_returns_none_when_missing(tile_area, existing_mosaic_version):
    itempath = coastlineItemPath(
        MOSAIC_DATASET_ID, existing_mosaic_version, time="1900"
    )
    with pytest.warns(UserWarning):
        assert MosaicLoader(itempath).load(tile_area) is None


def test_multiyear_loader_returns_shortest_composite_first(composite_sets):
    annual, three_year = composite_sets
    assert list(annual.year.values) == ["2021", "2022"]
    # 3 year composites are labelled by their middle year
    assert list(three_year.year.values) == ["2021", "2022"]


def test_multiyear_loader_adds_water_indices(composite_sets):
    for ds in composite_sets:
        assert {"twndwi", "mndwi", "ndwi", "nirwi"} <= set(ds.data_vars)


def test_multiyear_loader_single_composite_returns_dataset(
    tile_area, existing_mosaic_version
):
    output = MultiyearMosaicLoader(
        2021, 2021, years_per_composite=1, version=existing_mosaic_version
    ).load(tile_area)
    assert isinstance(output, xr.Dataset)


def test_multiyear_loader_does_not_change_input():
    years_per_composite = [3, 1]
    MultiyearMosaicLoader(2021, 2022, years_per_composite=years_per_composite)
    assert years_per_composite == [3, 1]


def test_set_year_to_middle_year():
    ds = xr.Dataset(coords=dict(year=["2020/2022", "2021/2023"]))
    assert list(_set_year_to_middle_year(ds).year.values) == ["2021", "2022"]


def test_proj_odc_loader_requires_epsg_column(tile_area):
    with pytest.raises(ValueError, match="epsg"):
        ProjOdcLoader().load([], gpd.GeoDataFrame(tile_area.drop(columns="epsg")))


def test_schema():
    contours = gpd.GeoDataFrame(
        dict(year=[2021], certainty=["good"], eez_territory=["FJI"]),
        geometry=[LineString([(0, 0), (1, 1)])],
    )
    schema = _schema(contours, "LineString", dict(certainty="str:30"))
    assert schema == dict(
        properties=dict(year="int:4", certainty="str:30", eez_territory="str:3"),
        geometry="LineString",
    )

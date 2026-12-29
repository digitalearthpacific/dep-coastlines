import json
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import rioxarray as rx
import rustac
import xarray as xr
from dep_tools.aws import write_to_s3
from dep_tools.namers import GenericItemPath, S3ItemPath
from pyogrio import list_layers
from pystac import Asset, Item
from pystac_client import Client
from shapely.geometry import LineString

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.config import MOSAIC_DATASET_ID, VECTOR_DATASET_ID
from dep_coastlines.io import (
    WATER_INDEX_ASSET,
    CoastlineWriter,
    MosaicLoader,
    MultiyearMosaicLoader,
    ProjOdcLoader,
    coastlines_stac_item,
)
from dep_coastlines.io.MosaicLoader import _set_year_to_middle_year
from dep_coastlines.io.source_items import (
    SOURCE_ITEMS_ASSET,
    combine_source_items,
    landsat_source_items,
)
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


def test_multiyear_loader_lists_no_landsat_items_for_old_mosaics(
    tile_area, existing_mosaic_version
):
    # Mosaics made before 0.9 have no lists of Landsat scenes
    loader = MultiyearMosaicLoader(
        2021, 2021, years_per_composite=1, version=existing_mosaic_version
    )
    with pytest.warns(UserWarning, match="no list of Landsat scenes"):
        loader.load(tile_area)
    assert loader.landsat_items == []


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


@pytest.fixture(scope="module")
def released_output_url(tile_area) -> str:
    """The released coastlines outputs of the test tile, without extension."""
    itempath = coastlineItemPath(VECTOR_DATASET_ID, "0.8.4dev4", time="1999/2025")
    return itempath.path(tile_area.index[0], ext="", absolute=True)


@pytest.fixture(scope="module")
def water_index(released_output_url) -> xr.Dataset:
    """A small island in a released water index, with a variable for each
    year as returned by :class:`dep_coastlines.vector.Cleaner`. The tile
    corner is all ocean (all NaN), which rio-stac can't summarise."""
    raster = rx.open_rasterio(f"{released_output_url}.tif")
    assert isinstance(raster, xr.DataArray)
    # Each band is a year, named in the band descriptions
    years = list(raster.attrs["long_name"])
    return (
        raster.isel(x=slice(0, 350), y=slice(0, 600))
        .assign_coords(band=years)
        .rename(band="year")
        .to_dataset("year")
    )


@pytest.fixture
def local_itempath(tmp_path) -> S3ItemPath:
    """An item path whose absolute paths are in a local folder, so a STAC
    Item can be made from written files without writing to S3."""
    return S3ItemPath(
        bucket="unused",
        sensor="ls",
        dataset_id=VECTOR_DATASET_ID,
        version="0.9.0",
        time="1999_2025",
        full_path_prefix=str(tmp_path),
    )


def _stac_item(
    itempath, tile, water_index, has_rates_of_change, folder, source_items=None
):
    """Write `water_index` as :class:`CoastlineWriter` does, but to `folder`,
    and make the STAC Item from what was found while writing it."""
    raster_metadata = write_to_s3(
        water_index,
        itempath.path(tile, WATER_INDEX_ASSET),
        bucket="unused",
        use_odc_writer=False,
        # Has the one method write_to_s3 uses, so stands in for a boto3 client
        client=LocalS3Client(folder),  # pyright: ignore[reportArgumentType]
    )
    return coastlines_stac_item(
        itempath, tile, raster_metadata, has_rates_of_change, source_items
    )


def test_coastlines_stac_item(tmp_path, local_itempath, tile_area, water_index):
    tile = tile_area.index[0]
    item = _stac_item(
        local_itempath, tile, water_index, True, folder=tmp_path / "uploaded"
    )

    assert item.id == local_itempath.basename(tile)
    assert item.properties["start_datetime"] == "1999-01-01T00:00:00Z"
    assert item.properties["end_datetime"] == "2025-12-31T23:59:59Z"
    assert item.properties["dep:tile_id"] == "63,19"

    assert set(item.assets) == {WATER_INDEX_ASSET, "coastlines", "rates_of_change"}
    # One asset for the multi-band raster, with a band for each year
    bands = item.assets[WATER_INDEX_ASSET].extra_fields["raster:bands"]
    assert len(bands) == len(water_index.data_vars)
    assert item.assets["coastlines"].href == local_itempath.path(
        tile, ext=".gpkg", absolute=True
    )
    assert item.assets["rates_of_change"].href.endswith("_roc.gpkg")
    assert item.assets["coastlines"].media_type == "application/geopackage+sqlite3"


def test_coastlines_stac_item_does_not_read_the_raster(
    tmp_path, local_itempath, tile_area, water_index
):
    # The raster is saved away from its URL, so it can't be read back
    tile = tile_area.index[0]
    item = _stac_item(
        local_itempath, tile, water_index, False, folder=tmp_path / "uploaded"
    )
    raster = item.assets[WATER_INDEX_ASSET]
    assert not Path(raster.href).exists()
    assert raster.extra_fields["file:size"] > 0
    assert item.properties["proj:epsg"] == 32660


def test_coastlines_stac_item_with_an_empty_year(
    tmp_path, local_itempath, tile_area, water_index
):
    # Some released tiles have years with no valid data
    with_empty_year = water_index.copy()
    with_empty_year["1999"] = with_empty_year["1999"] * np.nan
    item = _stac_item(
        local_itempath, tile_area.index[0], with_empty_year, False, folder=tmp_path
    )
    bands = item.assets[WATER_INDEX_ASSET].extra_fields["raster:bands"]
    assert bands[0]["statistics"]["valid_percent"] == 0
    assert bands[1]["statistics"]["valid_percent"] > 0


def test_coastlines_stac_item_without_rates_of_change(
    tmp_path, local_itempath, tile_area, water_index
):
    item = _stac_item(
        local_itempath, tile_area.index[0], water_index, False, folder=tmp_path
    )
    assert set(item.assets) == {WATER_INDEX_ASSET, "coastlines"}


def test_coastlines_stac_item_with_source_items(
    tmp_path, tile_area, water_index, landsat_items
):
    # Not an S3ItemPath, so dep-tools writes the list to the local folder
    itempath = GenericItemPath(
        sensor="ls",
        dataset_id=VECTOR_DATASET_ID,
        version="0.9.0",
        time="1999_2025",
        full_path_prefix=str(tmp_path),
    )
    item = _stac_item(
        itempath,
        tile_area.index[0],
        water_index,
        True,
        folder=tmp_path / "uploaded",
        source_items=landsat_items,
    )
    href = item.assets[SOURCE_ITEMS_ASSET].href
    assert href == itempath.path(
        tile_area.index[0], SOURCE_ITEMS_ASSET, ext=".parquet", absolute=True
    )
    written = rustac.read_sync(href)["features"]
    assert [i["id"] for i in written] == [i["id"] for i in landsat_items]


@pytest.fixture(scope="module")
def landsat_items(tile_area) -> list[dict]:
    """A few Landsat scenes over the test tile, as STAC Item dicts."""
    search = Client.open("https://landsatlook.usgs.gov/stac-server").search(
        collections=["landsat-c2l2-sr"],
        intersects=tile_area.geometry.iloc[0],
        datetime="2021-01/2021-03",
        max_items=4,
    )
    items = [item.to_dict() for item in search.items()]
    assert len(items) == 4
    return items


def _write_source_items(items: list[dict], path: Path) -> str:
    rustac.write_sync(str(path), items)
    return str(path)


def test_combine_source_items_drops_repeats(tmp_path, landsat_items):
    hrefs = [
        _write_source_items(landsat_items[:3], tmp_path / "a.parquet"),
        _write_source_items(landsat_items[1:], tmp_path / "b.parquet"),
    ]
    combined = combine_source_items(hrefs)
    assert [i["id"] for i in combined] == [i["id"] for i in landsat_items]


def test_landsat_source_items(tmp_path, landsat_items):
    def mosaic_item(name: str, href: str | None) -> Item:
        item = Item(name, None, None, datetime(2021, 1, 1), {})
        if href is not None:
            item.add_asset(SOURCE_ITEMS_ASSET, Asset(href))
        return item

    mosaics = [
        mosaic_item(
            "2021", _write_source_items(landsat_items[:2], tmp_path / "a.parquet")
        ),
        mosaic_item(
            "2020_2022", _write_source_items(landsat_items, tmp_path / "b.parquet")
        ),
        mosaic_item("old", None),
    ]
    with pytest.warns(UserWarning, match="old"):
        items = landsat_source_items(mosaics)
    assert [i["id"] for i in items] == [i["id"] for i in landsat_items]


class LocalS3Client:
    """Stands in for a boto3 S3 client, saving objects to a local folder.

    :func:`dep_tools.aws.write_to_s3` accepts a client, so a
    :class:`CoastlineWriter` can write its real outputs without S3.
    """

    def __init__(self, folder: Path):
        self._folder = folder

    def put_object(self, Bucket: str, Key: str, Body, **kwargs) -> dict:
        path = self._folder / Key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(Body.encode() if isinstance(Body, str) else Body)
        return {"ResponseMetadata": {"HTTPStatusCode": 200}}


@pytest.fixture(scope="module")
def released_vectors(released_output_url, water_index):
    """The released coastlines and rates of change within `water_index`."""
    bounds = tuple(water_index.rio.bounds())
    return (
        gpd.read_file(f"{released_output_url}.gpkg", bbox=bounds),
        gpd.read_file(f"{released_output_url}_roc.gpkg", bbox=bounds),
    )


def test_coastline_writer(
    tmp_path, local_itempath, tile_area, water_index, released_vectors
):
    tile = tile_area.index[0]
    coastlines, rates_of_change = released_vectors
    writer = CoastlineWriter(local_itempath, client=LocalS3Client(tmp_path))
    paths = writer.write((water_index, coastlines, rates_of_change), tile)

    assert paths == [
        local_itempath.path(tile, WATER_INDEX_ASSET, ext=".tif"),
        local_itempath.path(tile, ext=".gpkg"),
        local_itempath.path(tile, ext="_roc.gpkg"),
        local_itempath.stac_path(tile),
    ]
    # The water index is a float32 COG, with each band named for its year
    with rasterio.open(tmp_path / paths[0]) as raster:
        assert raster.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG"
        assert raster.dtypes[0] == "float32"
        assert list(raster.descriptions) == list(water_index.data_vars)
        assert raster.tags()["dep_version"] == local_itempath.version
    assert len(gpd.read_file(tmp_path / paths[1])) == len(coastlines)
    assert len(gpd.read_file(tmp_path / paths[2])) == len(rates_of_change)
    # Layers are named with the tile id as in the file names
    tile_id = local_itempath._format_item_id(tile, join_str="_")
    assert list_layers(tmp_path / paths[1])[:, 0].tolist() == [f"lines_{tile_id}"]
    assert list_layers(tmp_path / paths[2])[:, 0].tolist() == [f"roc_{tile_id}"]
    item = json.loads((tmp_path / paths[3]).read_text())
    assert set(item["assets"]) == {WATER_INDEX_ASSET, "coastlines", "rates_of_change"}

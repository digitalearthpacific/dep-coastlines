import geopandas as gpd
import pandas as pd
import pytest
import xarray as xr
from dep_tools.searchers import LandsatPystacSearcher
from dep_tools.stac_utils import use_alternate_s3_href
from odc.geo.types import AnchorEnum
from odc.geo.xr import to_cog
from odc.stac import configure_s3_access
from pystac_client import Client
from shapely.geometry import box

from dep_coastlines.io import ProjOdcLoader
from dep_coastlines.raster.mosaic import MosaicProcessor
from dep_coastlines.tide_utils import tides_for_items

TIDES = xr.DataArray([0.0], dims="time")


def test_mosaic_processor_always_scales():
    assert MosaicProcessor(TIDES).scale_and_offset
    assert MosaicProcessor(TIDES, scale_and_offset=True).scale_and_offset


def test_mosaic_processor_rejects_unscaled_data():
    with pytest.raises(ValueError, match="scale_and_offset cannot be False"):
        MosaicProcessor(TIDES, scale_and_offset=False)


@pytest.fixture(scope="module")
def small_mosaic() -> xr.Dataset:
    """A mosaic of a few months of real Landsat data over a small coastal area
    of tile (63, 19), made the same way as scripts/create_mosaic.py."""
    area = gpd.GeoDataFrame(
        dict(epsg=[32660]),
        geometry=[box(178.55, -18.05, 178.6, -18.0)],
        index=pd.MultiIndex.from_tuples([(63, 19)], names=["column", "row"]),
        crs=4326,
    )
    items = LandsatPystacSearcher(
        search_intersecting_pathrows=True,
        datetime="2021-01/2021-06",
        client=Client.open(
            "https://landsatlook.usgs.gov/stac-server", modifier=use_alternate_s3_href
        ),
        collections=["landsat-c2l2-sr"],
    ).search(area)
    configure_s3_access(cloud_defaults=True, requester_pays=True)
    data = ProjOdcLoader(
        chunks=dict(band=1, time=1, x=8192, y=8192),
        bands=["qa_pixel", "nir08", "swir16", "swir22", "red", "blue", "green"],
        clip_to_areas=True,
        dtype="float32",
        anchor=AnchorEnum.CENTER,
    ).load(items, area)
    processor = MosaicProcessor(tides_for_items(items, area), mask_clouds=True)
    return processor.process(data, area).compute()


@pytest.mark.aws
def test_mosaic_bands_can_be_written(small_mosaic):
    # Each band's nodata must fit its type, or writing the COG fails
    for name, band in small_mosaic.data_vars.items():
        assert len(to_cog(band)) > 0, name


@pytest.mark.aws
def test_mosaic_count_has_no_nodata(small_mosaic):
    assert small_mosaic["count"].dtype == "int16"
    assert small_mosaic["count"].odc.nodata is None

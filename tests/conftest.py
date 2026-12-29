import geopandas as gpd
import pandas as pd
import pytest
import rioxarray as rx
import xarray as xr
from shapely.geometry import box

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.config import VECTOR_DATASET_ID

# Released outputs of the whole pipeline, used as realistic inputs to the
# rates of change and certainty functions.
EXISTING_VECTOR_VERSION = "0.8.4dev4"
EXISTING_VECTOR_YEARS = "1999/2025"
# A small island in the northwest corner of tile (63, 19), in the tile's CRS
# (EPSG:32660)
WINDOW_BOUNDS = (561_570, -2_060_910, 572_070, -2_042_910)


@pytest.fixture(scope="session")
def tile_area() -> gpd.GeoDataFrame:
    """Tile (63, 19) of the analysis grid, in Fiji. It is in the debug grid.

    The loaders only use the index of the area (the tile id), so the analysis
    grid isn't needed.
    """
    return gpd.GeoDataFrame(
        dict(epsg=[32660]),
        geometry=[box(178, -18, 179, -17)],
        index=pd.MultiIndex.from_tuples([(63, 19)], names=["column", "row"]),
        crs=4326,
    )


@pytest.fixture(scope="session")
def existing_vector_version() -> str:
    """A coastlines version on the current grid that is on S3, so tests don't
    depend on the current version having been run."""
    return "0.9.0"


@pytest.fixture(scope="session")
def existing_vector_years() -> str:
    """The full period of `existing_vector_version`, so tests don't depend on
    the current years having been run."""
    return EXISTING_VECTOR_YEARS


@pytest.fixture(scope="session")
def existing_mosaic_version() -> str:
    """A mosaic version that is on S3, so tests don't depend on the current
    version having been run. The cloud model of the same version is in the
    package."""
    return "0.8.1"


@pytest.fixture(scope="session")
def existing_output_url(tile_area) -> str:
    itempath = coastlineItemPath(
        VECTOR_DATASET_ID, EXISTING_VECTOR_VERSION, time=EXISTING_VECTOR_YEARS
    )
    return itempath.path(tile_area.index[0], ext="", absolute=True)


@pytest.fixture(scope="session")
def existing_coastlines(existing_output_url) -> gpd.GeoDataFrame:
    return gpd.read_file(f"{existing_output_url}.gpkg", bbox=WINDOW_BOUNDS).clip(
        box(*WINDOW_BOUNDS)
    )


@pytest.fixture(scope="session")
def existing_roc_points(existing_output_url) -> gpd.GeoDataFrame:
    return gpd.read_file(f"{existing_output_url}_roc.gpkg", bbox=WINDOW_BOUNDS)


@pytest.fixture(scope="session")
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

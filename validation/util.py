"""Utility functions."""

from pathlib import Path

import geopandas as gpd
import netCDF4  # see note in calculate_tides.py
import pandas as pd
import rioxarray as rx
from coastlines.raster import tide_cutoffs
from odc.geo import Resolution
from odc.geo.geobox import GeoBox
from odc.geo.geom import Geometry
from odc.geo.xr import xr_zeros
from retry import retry
from rioxarray.merge import merge_arrays
from s3fs import S3FileSystem
from xarray import DataArray, concat

from dep_coastlines.common import (
    coastlineItemPath,
    continental_gpkg,
    continental_s3_folder,
)
from dep_coastlines.config import (
    HTTPS_PREFIX,
    VECTOR_DATASET_ID,
    VECTOR_DATETIME,
    VECTOR_VERSION,
)
from dep_coastlines.grid import buffered_grid
from dep_coastlines.io import WATER_INDEX_ASSET
from dep_coastlines.tide_utils import tides_lowres

# Shorelines digitised from imagery, kept with the code
VALIDATION_LINES_DIR = Path(__file__).parent / "lines"
# Lines digitised from Sentinel-2 mosaics, used for rates of change validation
S2_VALIDATION_LINES_FILE = VALIDATION_LINES_DIR / "s2_validation_lines_2.gpkg"

# Validation results are kept per coastlines version
VALIDATION_OUTPUT_DIR = Path("data/validation") / VECTOR_VERSION
VALIDATION_FIGURES_DIR = Path("docs/validation") / VECTOR_VERSION
ANNUAL_LINES_OF_DIFFERENCE_FILE = (
    VALIDATION_OUTPUT_DIR / "annual_lines_of_difference.gpkg"
)
ROC_VALIDATION_FILE = VALIDATION_OUTPUT_DIR / "rates_of_change_validation.gpkg"


@retry(tries=3)
def load_coastlines(
    geom,
    layer: str = "shorelines_annual",
    year: int | None = None,
    buffer: float | None = 100,
):
    """Load coastlines from the continental GeoPackage of VECTOR_VERSION,
    clipped to the bounds of `geom` buffered by `buffer`.

    The GeoPackage is downloaded from S3 if it is not already local.
    """
    buffered_geom = geom.buffer(buffer) if buffer is not None else geom
    bounds = (
        buffered_geom.total_bounds.tolist()
        if isinstance(buffered_geom, gpd.GeoDataFrame)
        else buffered_geom.union_all().bounds
    )
    coastlines = gpd.read_file(
        downloaded_continental_gpkg(VECTOR_VERSION),
        layer=layer,
        bbox=bounds,
        engine="pyogrio",
        use_arrow=True,
    )
    # Features may span a whole territory, so keep only the part near geom
    coastlines = coastlines.clip(bounds)
    if year:
        coastlines = coastlines.loc[coastlines.year == year]
    return coastlines


def downloaded_continental_gpkg(version: str) -> Path:
    """The local continental GeoPackage of `version`, downloaded from S3 the
    first time it is needed.

    Args:
        version: The continental version, e.g. "0.9.0".

    Returns:
        The path of the local GeoPackage.
    """
    local_path = continental_gpkg(version)
    if not local_path.exists():
        local_path.parent.mkdir(parents=True, exist_ok=True)
        # Download to a temporary name, so an interrupted download (the file
        # is a few GB) isn't mistaken for a finished one
        partial_path = local_path.with_suffix(".gpkg.partial")
        S3FileSystem(anon=True).get(
            f"{continental_s3_folder(version)}/{local_path.name}", str(partial_path)
        )
        partial_path.rename(local_path)
    return local_path


@retry(tries=3)
def load_coastlines_raster_for_geometry(geometry, year, grid=None) -> DataArray:
    if grid is None:
        grid = buffered_grid()
    # get index of grid cells for geometry
    indices = grid[grid.intersects(geometry.union_all())].index
    itemPath = coastlineItemPath(
        dataset_id=VECTOR_DATASET_ID, version=VECTOR_VERSION, time=VECTOR_DATETIME
    )

    def load_file(path, year) -> DataArray:
        da = rx.open_rasterio(path, chunks=True)
        # Coastline rasters are single files, so this is never a list
        assert isinstance(da, DataArray)
        da_year = da.isel(band=da.attrs["long_name"].index(str(year)))
        da_year.attrs["long_name"] = None
        return da_year  # .rio.clip([geometry.to_crs(da_year.rio.crs).union_all()])

    # dep-tools annotates item_id as a one-element tuple, but tile ids are
    # (column, row) pairs
    if len(indices) > 1:
        arrays = [
            load_file(
                f"{HTTPS_PREFIX}/{itemPath.path(item_id, WATER_INDEX_ASSET)}",  # pyright: ignore[reportArgumentType]
                year,
            )
            for item_id in indices
        ]
        return merge_arrays(arrays)

    return load_file(
        f"{HTTPS_PREFIX}/{itemPath.path(indices[0], WATER_INDEX_ASSET)}",  # pyright: ignore[reportArgumentType]
        year,
    )


def _get_da(gdf, crs=None, time=None):
    assigned_crs = gdf.crs if crs is None else crs
    resolution = Resolution(3300, 3300)

    geobox = GeoBox.from_geopolygon(
        Geometry(gdf.iloc[0].geometry, crs=gdf.crs).to_crs(assigned_crs),
        resolution=resolution,
    )
    assigned_time = time if time is not None else [gdf.iloc[0]["time"]]
    return xr_zeros(
        geobox,
        chunks=(1000, 1000),
    ).expand_dims(time=assigned_time)


def make_tides(gdf, crs=None, time=None):
    return tides_lowres(_get_da(gdf, crs, time)).squeeze(drop=True)


def mean_tide_cutoffs(gdf: gpd.GeoDataFrame) -> tuple[DataArray, DataArray]:
    """Calculate the low and high tide cutoffs for each area in `gdf`, from
    tides modelled across the Landsat record, and average them."""
    # Landsat revisit time
    all_time = pd.date_range(start="1984", end="2025", freq="16d").tolist()
    mins: list[DataArray] = []
    maxes: list[DataArray] = []
    for i in range(len(gdf)):
        tides = make_tides(gdf.iloc[[i]], crs=3832, time=all_time)
        # First arg is not used
        amin, amax = tide_cutoffs(ds=None, tides_da=tides)
        mins.append(amin.expand_dims(id=1))
        maxes.append(amax.expand_dims(id=1))

    # I assume that areas won't overlap, but we might need to consider that
    return concat(mins, dim="id").mean(dim="id"), concat(maxes, dim="id").mean(dim="id")

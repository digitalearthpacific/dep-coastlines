"""Utility functions."""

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
from xarray import DataArray, concat

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.config import (
    HTTPS_PREFIX,
    VECTOR_DATASET_ID,
    VECTOR_DATETIME,
    VECTOR_VERSION,
)
from dep_coastlines.grid import buffered_grid
from dep_coastlines.tide_utils import tides_lowres

# Local copies of earlier continental outputs, compared against in validation
CURRENT_COASTLINES_OUTPUT = "data/processed/0-7-0-54/dep_ls_coastlines_0-7-0-54.gpkg"
NEXT_GEN_COASTLINES_OUTPUT = "data/processed/0.8.2/dep_ls_coastlines_0.8.2.gpkg"


@retry(tries=3)
def load_coastlines(
    geom,
    layer: str = "shorelines_annual",
    year: int | None = None,
    buffer: float = 100,
    use_next_gen: bool = False,
):
    buffered_geom = geom.buffer(buffer) if buffer is not None else geom
    coastlines_file = (
        NEXT_GEN_COASTLINES_OUTPUT if use_next_gen else CURRENT_COASTLINES_OUTPUT
    )
    coastlines = gpd.read_file(
        coastlines_file,
        layer=layer,
        bbox=(
            buffered_geom.total_bounds.tolist()
            if isinstance(buffered_geom, gpd.GeoDataFrame)
            else buffered_geom.union_all().bounds
        ),
        engine="pyogrio",
        use_arrow=True,
    )
    if year:
        coastlines = coastlines[coastlines.year == year]
    return coastlines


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

    if len(indices) > 1:
        arrays = [
            load_file(f"{HTTPS_PREFIX}/{itemPath.path(item_id)}", year)
            for item_id in indices
        ]
        return merge_arrays(arrays)

    return load_file(f"{HTTPS_PREFIX}/{itemPath.path(indices[0])}", year)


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
    mins = []
    maxes = []
    for i in range(len(gdf)):
        tides = make_tides(gdf.iloc[[i]], crs=3832, time=all_time)
        # First arg is not used
        amin, amax = tide_cutoffs(ds=None, tides_da=tides)
        mins.append(amin.expand_dims(id=1))
        maxes.append(amax.expand_dims(id=1))

    # I assume that areas won't overlap, but we might need to consider that
    return concat(mins, dim="id").mean(dim="id"), concat(maxes, dim="id").mean(dim="id")

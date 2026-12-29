from coastlines.raster import tide_cutoffs
from dep_tools.searchers import LandsatPystacSearcher
from dep_tools.stac_utils import use_alternate_s3_href
from eo_tides import pixel_tides
from geopandas import GeoDataFrame
from odc.geo import AnchorEnum
from pystac import Item, ItemCollection
from pystac_client import Client as PystacClient
from xarray import DataArray, Dataset

from dep_coastlines.config import (
    MOSAIC_DATETIME,
    STAC_CATALOG_URL,
    STAC_COLLECTIONS,
    TIDE_MODEL,
)
from dep_coastlines.io import ProjOdcLoader


def tides_for_area(
    area: GeoDataFrame, datetime: str = MOSAIC_DATETIME, **kwargs
) -> DataArray:
    """Calculate tides for all landsat scenes in the given area and time.

    Args:
        area: The area or areas in which to search.
        datetime: The datetime string, passed to :func:`pystac_client.Client.search`.
        **kwargs: Additional arguments passed to :func:`tides_for_items`.

    Returns:
        Low resolution tide heights, as returned by :func:`tides_lowres`.
    """
    # The USGS catalog links to https assets; use the s3 copies instead
    modifier = (
        use_alternate_s3_href
        if STAC_CATALOG_URL == "https://landsatlook.usgs.gov/stac-server"
        else None
    )
    client = PystacClient.open(
        STAC_CATALOG_URL,
        modifier=modifier,
    )
    items = LandsatPystacSearcher(
        search_intersecting_pathrows=True,
        datetime=datetime,
        client=client,
        collections=STAC_COLLECTIONS,
    ).search(area)
    return tides_for_items(items, area, **kwargs)


def tides_for_items(
    items: ItemCollection | list[Item], area: GeoDataFrame, **kwargs
) -> DataArray:
    """Calculate tides for the given landsat scenes.

    Only the red band is loaded, to give the times and pixel grid the tides
    are modelled on.

    Args:
        items: The landsat scenes.
        area: The area to load, with an "epsg" column giving its CRS.
        **kwargs: Additional arguments passed to :func:`tides_lowres`.

    Returns:
        Low resolution tide heights, as returned by :func:`tides_lowres`.
    """
    scenes = ProjOdcLoader(
        chunks=dict(band=1, time=1, x=8192, y=8192),
        resampling="cubic",
        fail_on_error=False,
        bands=["red"],
        clip_to_areas=True,
        dtype="float32",
        anchor=AnchorEnum.CENTER,
    ).load(items, area)

    return tides_lowres(scenes, **kwargs)


def tides_lowres(
    data: Dataset | DataArray, tide_directory: str = "data/raw/tidal_models"
) -> DataArray:
    """Model tide heights at each time of `data`, on a coarse (3.3 km) grid.

    Args:
        data: Data whose times and extent the tides are modelled for.
        tide_directory: The folder holding the tide model files.

    Returns:
        Tide heights in meters, with dimensions ("time", "y", "x"). Times are
        strings, so callers need to convert them to match their data.
    """
    tides = pixel_tides(
        data,
        resample=False,
        model=TIDE_MODEL,
        directory=tide_directory,
        resolution=3300,
        parallel=False,  # not doing parallel since it seemed to be slower
        # Even the extrapolated data leaves some coastal areas masked as lakes
        extrapolate=True,
    ).transpose("time", "y", "x")

    tides.coords["time"] = tides.coords["time"].astype("str")
    return tides


def filter_by_tides(ds: Dataset, tides_lr: DataArray) -> Dataset:
    """Mask pixels of `ds` whose tide height is outside the target range.

    The range is found from the full time series of `tides_lr` (see
    :func:`coastlines.raster.tide_cutoffs`). Times that `ds` and `tides_lr`
    don't share are dropped, as are times with no pixels in range.

    Args:
        ds: The data to filter.
        tides_lr: Low resolution tide heights, as returned by
            :func:`tides_lowres`, with times of the same type as `ds`.

    Returns:
        `ds` with out of range pixels set to null.
    """
    # first argument is not used
    tide_cutoff_min, tide_cutoff_max = tide_cutoffs(
        ds=None, tides_da=tides_lr, tide_centre=0.0
    )

    # Keep only the times in both
    shared_times = ds.time[ds.time.isin(tides_lr.time)]
    tides_lr = tides_lr.sel(time=shared_times)
    ds = ds.sel(time=shared_times)

    tide_bool_lr = (tides_lr >= tide_cutoff_min) & (tides_lr <= tide_cutoff_max)

    # Filter to times that have _any_ tides within the range.
    # (this will load lr data into memory)
    ds = ds.sel(time=tide_bool_lr.sum(dim=["x", "y"]) > 0)

    # Filter tides again, now that there are fewer times
    tides_lr = tides_lr.sel(time=tides_lr.time[tides_lr.time.isin(ds.time)])

    tide_cutoff_min_hr = tide_cutoff_min.interp(x=ds.x, y=ds.y)
    tide_cutoff_max_hr = tide_cutoff_max.interp(x=ds.x, y=ds.y)

    tides_hr = tides_lr.chunk(time=1).interp(x=ds.x, y=ds.y)

    # This will load cutoff arrays into memory
    tide_bool_hr = (tides_hr >= tide_cutoff_min_hr) & (tides_hr <= tide_cutoff_max_hr)

    # Apply mask, and load in corresponding tide masked data
    return ds.where(tide_bool_hr)

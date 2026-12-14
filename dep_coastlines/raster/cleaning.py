from pathlib import Path
from typing import overload

import geopandas as gpd
import numpy as np
import rioxarray as rx
import xarray as xr
from geocube.api.core import make_geocube
from numpy import isfinite
from odc.algo import mask_cleanup
from rasterio.warp import transform_bounds
from scipy.ndimage import (
    binary_dilation,
    gaussian_filter,
    generate_binary_structure,
    label,
)
from shapely.geometry import box
from skimage.morphology import disk
from xarray import DataArray, Dataset

from dep_coastlines.grid import aoi_raster


def prepare_water_index(water_index: DataArray) -> DataArray:
    """Remove infinite values from the water index and smooth each year.

    Args:
        water_index: The water index, with dims x, y & year and a CRS.

    Returns:
        The smoothed water index, null where the input was not finite.
    """
    # The smoothing only works across x and y, so all years go at once
    return smooth_gaussian(water_index.where(isfinite(water_index)))


def mask_to_coastal_zone(water_index: DataArray, medians: Dataset) -> DataArray:
    """Mask the water index to land and the ocean next to it, for each year.

    Removes areas mistaken for land (often unmasked clouds) that aren't
    connected to known land, ocean far from land, and inland water.

    Args:
        water_index: The water index for each year, with dims x, y & year
            and a CRS. Negative values are land.
        medians: The median over all years of each water index, with the
            variables `ndwi`, `mndwi` and `nirwi`, null where there's no
            data. See :func:`water_index_medians`.

    Returns:
        `water_index`, null outside the coastal zone.
    """
    # Since we are operating using a buffer around the gadm boundary (see grid.py),
    # there are a lot of inland areas which we need to make sure are coded as land.
    # This is most important when we are detecting inland water below.
    gadm_land = load_gadm_land(water_index)

    # places missed likely because they only appeared in portions
    # of the time period (like e.g. volcanos).
    land_additions = load_land_additions(water_index)

    # Erode gadm land significantly to ensure land-ocean boundaries which are
    # mismapped (include too much land) is not included.
    core_land = mask_cleanup(gadm_land, mask_filters=[("erosion", 60)]) | land_additions

    consensus_land = find_consensus_land(medians)
    consensus_water = find_consensus_water(medians)

    # Define candidate land as areas identified as land in this year's data.
    # This contains land, but also likely some areas misidentified due to
    # clouds that were not masked, etc. These areas will be further filtered.
    candidate_land = water_index < 0

    # Identify land areas connected in some way to consensus areas.
    connected_areas = remove_disconnected_land(
        consensus_land | core_land, candidate_land
    )

    # Define consensus land for each year as known land areas or places
    # connected to it.
    annual_consensus_land = core_land | connected_areas

    # Next, expand the analysis zone to include a collar of water, so
    # the coastline extraction can work. This is accomplished by iteratively
    # dilating land.
    analysis_zone = define_analysis_zone(
        core_land=annual_consensus_land,
        water_index=water_index,
    )

    # Mask areas outside the analysis zone
    water_index = water_index.where(analysis_zone)

    # Now remove inland water, defined as places not connected to the ocean.
    annual_inland_water = map_inland_water(
        consensus_land, consensus_water, gadm_land | land_additions, water_index
    )
    return water_index.where(~annual_inland_water)


def water_index_medians(mosaics: Dataset) -> Dataset:
    """Find the median of each water index over all years.

    Args:
        mosaics: Mosaics with the variables `ndwi`, `mndwi` and `nirwi` and
            a `year` dimension.

    Returns:
        The medians, null where there's no data in any year.
    """
    return mosaics[["ndwi", "mndwi", "nirwi"]].median(dim="year", skipna=True)


def find_consensus_land(medians: Dataset) -> DataArray:
    """Find land that all water indices agree on across years.

    Args:
        medians: The median over all years of each water index, with the
            variables `ndwi`, `mndwi` and `nirwi`.

    Returns:
        A boolean DataArray, true where every median is land.
    """
    return (medians.ndwi < 0) & (medians.mndwi < 0) & (medians.nirwi < 0)


def find_consensus_water(medians: Dataset) -> DataArray:
    """Find places any water index shows as water across years.

    Args:
        medians: The median over all years of each water index, with the
            variables `ndwi`, `mndwi` and `nirwi`.

    Returns:
        A boolean DataArray, true where any median is water. False where
        there's no data, unlike the inverse of :func:`find_consensus_land`.
    """
    return (medians.ndwi >= 0) | (medians.mndwi >= 0) | (medians.nirwi >= 0)


def define_analysis_zone(
    core_land: DataArray,
    water_index: DataArray,
    number_of_expansions: int = 64,
) -> DataArray:
    """Define the analysis zone for coastline extraction.

    Common water indices applied to Landsat data are sensitive to noise at
    low values, which can create false positive land detections in ocean. This
    pattern is often noticeable in ocean areas near coasts, particularly around
    small islands. This function is used to define an analysis zone around
    known land areas which includes as little ocean as possible (some ocean
    is needed to perform coastline delineation correctly). This is
    accomplished by iteratively expanding land areas only, as defined by the
    water index.

    Args:
        core_land: The starting land mask for each year. This should be as
            conservative as possible, while including all islands, etc.
        water_index: The water index used to determine whether a pixel is land or
            water. As is convention, negative values indicate land, positive water.
        number_of_expansions: The number of dilations to perform when extending land
            areas. Must be at least 2.
    Returns:
        An analysis mask, with the dims of `water_index` (x & y last).
    """
    land = (water_index < 0).transpose(..., "y", "x")
    zone = core_land.broadcast_like(land).transpose(*land.dims).values
    # Each dilation uses a radius of 2 pixels, since a radius of 1 does not
    # reach diagonal neighbours and leaves corners unfilled. disk(2) matches
    # odc's mask_cleanup ("dilation", 2).
    footprint = _for_each_year(disk(2).astype(bool), land.ndim)

    # Only expand from land in the zone, multiple times to fill between larger
    # areas. Each expansion adds the land it reaches, so all but the last can
    # run as repeated dilations limited to land. The last adds water too.
    reached_land = binary_dilation(
        zone & land.values,
        footprint,
        iterations=number_of_expansions - 1,
        mask=land.values,
    )
    zone = zone | binary_dilation(reached_land, footprint)
    return land.copy(data=zone)


def _for_each_year(footprint: np.ndarray, ndim: int) -> np.ndarray:
    """Add leading axes to a (y, x) footprint so it works on each year separately.

    The leading axes have size 3 (scipy's label needs it) and are empty
    except for the middle, so nothing connects across years.
    """
    leading_axes = ndim - footprint.ndim
    output = np.zeros((3,) * leading_axes + footprint.shape, dtype=footprint.dtype)
    output[(1,) * leading_axes] = footprint
    return output


def smooth_gaussian(da: DataArray, sigma: float = 0.799) -> DataArray:
    """Apply a 3x3 gaussian kernel to a DataArray.

    The convolution ignores nan values by using the kernel values for
    the non-nan pixels only, and scaling the divisor accordingly. A sigma
    value of 0.799 represents a "classic" 3x3 kernel with a center weight
    of approximately 1/4, side weights of approximately 1/8, and corner weights of
    approximately 1/16. Lower values more heavily weight the center.

    Edge pixels (those without a full 3x3 window) will be set to NaN.

    Args:
        da: A DataArray with dimensions `"x"` & `"y"`. Any other dimensions,
            such as year, are smoothed separately.
        sigma: Value for the sigma parameter as passed to
            :py:func:`scipy.ndimage.gaussian_filter`.

    Returns:
        The input DataArray with the smoothing applied, as float32 if the
        input is float32.
    """

    def kernel(sigma: float):
        """Returns a 2D Gaussian kernel array."""
        input = np.zeros((3, 3))
        input[1, 1] = 1
        return gaussian_filter(input, sigma)

    weights = DataArray(kernel(sigma), dims=("xw", "yw"))
    total = (
        da.fillna(0)
        .rolling(x=3, y=3, center=True)
        .construct(x="xw", y="yw")
        .dot(weights)
    )
    divisor = (
        (~da.isnull())
        .astype(int)
        .rolling(x=3, y=3, center=True)
        .construct(x="xw", y="yw")
        .dot(weights)
    )
    # The float64 kernel would make float32 input float64, doubling its memory.
    # Rounding back changes values by about 1 part in 17 million.
    output_dtype = np.result_type(da.dtype, np.float32)
    return (total / divisor).where(~da.isnull()).astype(output_dtype)


def remove_disconnected_land(
    certain_land: DataArray, candidate_land: DataArray
) -> DataArray:
    """Remove pixels from `candidate_land` that are not connected to `certain_land`.

    The implementation is to label the regions of candidate land (4-connected,
    separately for each year), then keep regions that contain any certain
    land. Though written for land, it works for any boolean areas, such as
    ocean.

    This is similar to but more restrictive than :func:`coastlines.vector.temporal_masking`.

    Args:
        certain_land: A boolean DataArray where true values represent known land
            areas.
        candidate_land: A boolean DataArray where true values represent locations
            we think could be land, if it is connected to known land areas.

    Returns:
        `candidate_land` with any pixels not connected to `certain_land`
        removed, with x & y as the last dims.
    """
    candidate = candidate_land.transpose(..., "y", "x")
    certain = certain_land.broadcast_like(candidate).transpose(*candidate.dims)

    # Label regions, with no connections between years
    structure = _for_each_year(generate_binary_structure(2, 1), candidate.ndim)
    zones, zone_count = label(candidate.values, structure)

    # Keep regions holding any certain land. Zone 0 is the background.
    connected = (
        np.bincount(
            zones.ravel(), weights=certain.values.ravel(), minlength=zone_count + 1
        )
        > 0
    )
    connected[0] = False
    return candidate.copy(data=connected[zones])


def map_inland_water(
    consensus_land: DataArray,
    consensus_water: DataArray,
    gadm_land: DataArray,
    water_index: DataArray,
) -> DataArray:
    """Map inland water bodies based on their lack of connection to ocean.

    Args:
        consensus_land: A boolean DataArray of land that all water indices
            agree on across years.
        consensus_water: A boolean DataArray of places any water index
            shows as water across years.
        gadm_land: A boolean DataArray of GADM land, not eroded, plus any
            other known land.
        water_index: The continuous water index for each year, where positive
            values indicate water and negative indicate land. Has dims x, y &
            year.

    Returns:
        A boolean DataArray with dims x, y and year indicating areas of inland
        water for each year.
    """
    # Define consensus ocean as places that are neither consensus nor GADM
    # land, a liberal definition of land since GADM doesn't generally include
    # inland water bodies (though it sometimes includes rivers in PNG and
    # Fiji, which are handled during certainty masking).
    consensus_ocean = ~(consensus_land | gadm_land)

    # Create an annual water map. It is places where the water index is
    # non-negative, and null places that are ocean or that the water indices
    # show as water. The second covers GADM drawn past the coast (or around a
    # whole atoll, like Sikaiana), which would otherwise cut the water next
    # to the coast off from the ocean. Gaps over land, or past the edge of
    # the tile, aren't water, so they can't join inland water (like Lake
    # Tegano on Rennell) to the ocean.
    annual_water = (water_index >= 0) | (
        (consensus_ocean | consensus_water) & water_index.isnull()
    )

    # Core ocean is consensus ocean eroded by 60 m
    core_ocean = mask_cleanup(consensus_ocean, mask_filters=[("erosion", 2)])

    # Define ocean for each year by removing water that is not connected to ocean
    annual_ocean = remove_disconnected_land(core_ocean, annual_water)

    return annual_water & ~annual_ocean


@overload
def fill_with_nearby_dates(xarr: DataArray) -> DataArray: ...
@overload
def fill_with_nearby_dates(xarr: Dataset) -> Dataset: ...
def fill_with_nearby_dates(xarr: DataArray | Dataset) -> DataArray | Dataset:
    """Fill missing values with those from the prior or following year.

    If both adjacent years are missing or null, the output will be null.
    If both adjacent years have data, the earlier year's is used.

    Args:
        xarr: An input xarray object with a "year" dimension, which is a string
            representation of a 4-digit year.

    Returns:
        The input with null values filled with values from adjacent years. If `xarr`
        is a :class:`DataArray` object, the same is returned.
    """

    years = xarr.year.values

    def nearby(offset: int):
        """The input for the year `offset` away, null where it's missing."""
        nearby_years = [str(int(year) + offset) for year in years]
        return xarr.reindex(year=nearby_years).assign_coords(year=years)

    # The earlier year goes first so it wins when both have data. Values come
    # from the unfilled input, so they move one year at most. Year goes first
    # as it did before.
    return xarr.fillna(nearby(-1)).fillna(nearby(1)).transpose("year", ...)


def load_gadm_land(ds: Dataset | DataArray) -> DataArray:
    """Load the land mask on the grid of `ds`.

    Args:
        ds: An xarray object with `"x"` & `"y"` dimensions and a CRS.

    Returns:
        A boolean DataArray, true for land, matching the grid of `ds`.
    """
    # This is a rasterized version of gadm. It seems better than any ESA product
    # at defining land (see for instance Vanuatu).
    land = aoi_raster()
    bounds = list(transform_bounds(ds.rio.crs, land.rio.crs, *ds.rio.bounds()))
    return land.rio.clip_box(*bounds).squeeze().rio.reproject_match(ds).astype(bool)


def load_land_additions(da: DataArray) -> DataArray:
    """Make a land mask from the polygons in data/land_areas_to_add.gpkg.

    The polygons mark land that the GADM land raster is missing, such as
    newly formed islands. They are added to the known land areas.

    Args:
        da: A DataArray with `"x"` & `"y"` dimensions and a CRS. The mask is
            made on its grid.

    Returns:
        A boolean (y, x) DataArray with the same coordinates as `da`, true
        where a polygon covers the pixel. It is all false when no polygons
        fall within the bounds of `da`.
    """
    assert da.rio.crs is not None
    additions = (
        # Relative to the repository, so this works from any directory
        gpd.read_file(Path(__file__).parents[2] / "data" / "land_areas_to_add.gpkg")
        .to_crs(da.rio.crs)
        .clip(box(*da.rio.bounds()))
    )
    # Most tiles have no additions, and make_geocube fails on an empty input,
    # so return an all-False (y, x) mask instead.
    if additions.empty:
        other_dims = {dim: 0 for dim in da.dims if dim not in ("y", "x")}
        return xr.full_like(da.isel(other_dims, drop=True), False, dtype=bool)
    additions["one"] = 1
    return make_geocube(additions, like=da, measurements=["one"]).one == 1

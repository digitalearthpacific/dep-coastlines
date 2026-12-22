"""Prepare the training data for the cloud model."""

from pathlib import Path
from typing import cast

import geopandas as gpd
import pandas as pd
import xarray as xr

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.config import MOSAIC_DATASET_ID, MOSAIC_VERSION
from dep_coastlines.io import MosaicLoader
from dep_coastlines.raster.water_indices import twndwi


def load_training_data() -> pd.DataFrame:
    """Extract mosaic values at the training points.

    Raises:
        FileNotFoundError: If the mosaic for a training point is missing.
    """
    training_points = gpd.read_file(
        Path(__file__).parent / "cloud_model_training_points.gpkg"
    )
    return load_point_values(training_points).reset_index(drop=True)


def load_point_values(points: gpd.GeoDataFrame) -> pd.DataFrame:
    """Extract Landsat values at training points.

    Args:
        points: A :class:`geopandas.GeoDataFrame` with columns "code",
            "time", "row", and "column". "code" indicates the name of the
            class represented (e.g. "cloud"), "time" is of the format
            `<year>`, `<year1>/<year2>` `<year1>,<year2>` or "all", representing
            a single year, a range of years, a list of years, or all years.
            A value of "all" is currently converted to "2020/2022".

    Returns:
        The input points with additional columns added.

    """
    points = _split_multiyears(_cast_all(points))
    # Loop over groups: groupby.apply drops the grouping columns in pandas 3
    return pd.concat(
        _pull_data_for_datetime(group) for _, group in points.groupby("time")
    )


def _split_multiyears(
    df: pd.DataFrame, time_column: str = "time", splitter: str = ","
) -> pd.DataFrame:
    """Split a list of years and/or year ranges into multiple rows.

    Args:
        df: The input data.
        time_column: The column containing the years.
        splitter: The character separating the entries.

    Returns:
        The input data with one row per entry.
    """
    # Some columns were entered as comma separated values, e.g. 1997,1999/2001
    df[time_column] = df[time_column].str.split(splitter)
    df = df.explode(time_column)
    df[time_column] = df[time_column].str.strip()
    return df


def _cast_all(df: pd.DataFrame, time_column: str = "time") -> pd.DataFrame:
    """Convert a value of "all" to "2020/2022".

    Args:
        df: The input data.
        time_column: The column containing the years.

    Returns:
        The input data, changed in place.
    """
    # Some time values were entered as "all", could be _all_ possible years,
    # for now just make it the biggest mosaic
    df.loc[df[time_column] == "all", time_column] = "2020/2022"
    return df


def _pull_data_for_datetime(
    df: gpd.GeoDataFrame,
    mosaic_dataset_id: str = MOSAIC_DATASET_ID,
    mosaic_version: str = MOSAIC_VERSION,
) -> pd.DataFrame:
    """Extract mosaic values for points at a single time.

    Args:
        df: Points sharing a single value in the "time" column.
        mosaic_dataset_id: The dataset id of the mosaics.
        mosaic_version: The version of the mosaics.

    Returns:
        The points with a column added for each mosaic band.
    """
    itempath = coastlineItemPath(
        dataset_id=mosaic_dataset_id,
        version=mosaic_version,
        time=df.time.iloc[0].replace("/", "_"),
    )
    loader = MosaicLoader(itempath=itempath)

    def _pull_data_for_cell(group: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        time, column, row = df.time.iloc[0], group.column.iloc[0], group.row.iloc[0]
        ds = loader.load(group.set_index(["column", "row"]))
        if ds is None:
            raise FileNotFoundError(
                f"No mosaic for {time} at column {column}, row {row}"
            )
        print(f"{time}|{column}|{row}")
        # Use the same water index the coastlines step gives the model, which
        # is calculated from the median bands, not the stored band
        ds["twndwi"] = twndwi(ds)
        return add_image_values(group, ds)

    return pd.concat(
        _pull_data_for_cell(group) for _, group in df.groupby(["column", "row"])
    )


def add_image_values(pts: gpd.GeoDataFrame, image: xr.Dataset) -> gpd.GeoDataFrame:
    """Add the values of the image at each point location to the points.

    Args:
        pts: The points.
        image: The image to read values from.

    Returns:
        The points, in EPSG:4326, with a column added for each image band.
    """
    assert image.rio.crs is not None
    pts_proj = pts.to_crs(image.rio.crs)
    # a DataArray with x & y coords
    pts_da = pts_proj.assign(x=pts_proj.geometry.x, y=pts_proj.geometry.y).to_xarray()

    # get a dataframe or series (for a single point)
    # I subset by .keys() or otherwise the coords get passed as columns, which
    # can wreak havoc since there is sometimes a time coord which clashes with the
    # point columns.
    # Selecting bands by name always gives a DataFrame or Series here, but
    # pyright can't tell from to_pandas()
    pt_values_i = cast(
        pd.DataFrame | pd.Series,
        (
            image.sel(pts_da[["x", "y"]], method="nearest")
            .squeeze()
            .compute()
            .to_pandas()
        )[image.keys()],
    )

    if isinstance(pt_values_i, pd.Series):
        pt_values_i = pt_values_i.to_frame().transpose()
        pt_values_i.index = pts.index

    return pd.concat([pts, pt_values_i], axis=1).to_crs(4326)

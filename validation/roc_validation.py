import geopandas as gpd
import pandas as pd
import xarray as xr
from coastlines.vector import annual_movements, calculate_regressions
from rasterio.enums import Resampling
from util import (
    ROC_VALIDATION_FILE,
    S2_VALIDATION_LINES_FILE,
    load_coastlines,
    load_coastlines_raster_for_geometry,
)

from dep_coastlines.vector import calculate_rates_of_change


def compare_roc(validation_contours):
    """Compare rates of change from the coastlines with rates of change from
    the validation lines at one site.

    The coastlines cover more years than the validation lines, so both rates
    of change are calculated using only the years found in both. The latest
    of those years is the baseline for both.
    """
    print(validation_contours.set_id.iloc[0])
    aoi = gpd.GeoSeries(
        validation_contours.buffer(distance=100, cap_style="flat")
        .union_all()
        .buffer(distance=-30),
        crs=validation_contours.crs,
    )
    shorelines_gdf = load_coastlines(aoi, buffer=None).clip(aoi)

    years = sorted(set(validation_contours.year).intersection(shorelines_gdf.year))
    validation_contours = validation_contours.loc[validation_contours.year.isin(years)]
    # The continental shorelines split each year into several features (by
    # certainty, side and territory), but rates of change are measured
    # against a single line per year, so join each year's pieces into one.
    # Dissolving also sorts by year, which all_time_stats needs.
    validation_shorelines = (
        shorelines_gdf.loc[shorelines_gdf.year.isin(years)]
        .dissolve(by="year")
        .reset_index()
    )

    water_for_contours = (
        xr.concat(
            [
                load_coastlines_raster_for_geometry(
                    validation_contours, year
                ).assign_coords(year=year)
                for year in years
            ],
            dim="year",
        )
        .to_dataset(name="twndwi")
        .fillna(1)
        .rio.reproject(3832, resolution=5, resampling=Resampling.bilinear)
    )

    points_gdf = calculate_rates_of_change(
        validation_shorelines,
        water_index=water_for_contours.twndwi,
        water_index_name="twndwi",
    ).reset_index()

    val_points_gdf = annual_movements(
        points_gdf[["uid", "geometry"]],
        validation_contours.set_index("year"),
        water_for_contours,
        max(years),
        "twndwi",
        max_valid_dist=5000,
    )
    common_columns = points_gdf.columns.intersection(val_points_gdf.columns)
    val_points_gdf = val_points_gdf[common_columns]
    val_points_gdf = calculate_regressions(val_points_gdf)

    return pd.concat(
        [
            points_gdf.add_prefix("cl_").set_index("cl_geometry"),
            val_points_gdf.add_prefix("val_").set_index("val_geometry"),
        ],
        axis=1,
    ).assign(
        # TODO: these aren't e.g. "mae" but rather abs error
        mae=lambda x: abs(x.cl_rate_time - x.val_rate_time),
        mse=lambda x: (x.cl_rate_time - x.val_rate_time) ** 2,
    )


def main():
    df = (
        gpd.read_file(S2_VALIDATION_LINES_FILE)
        .to_crs(3832)
        .groupby("set_id")
        # pandas 3 drops the grouping column from each group; add it back
        .apply(
            lambda lines: compare_roc(
                validation_contours=lines.assign(set_id=lines.name)
                .dissolve(by="year")
                .reset_index()
            )
        )
    )
    ROC_VALIDATION_FILE.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(df.reset_index(), geometry="level_1").to_file(ROC_VALIDATION_FILE)


if __name__ == "__main__":
    main()

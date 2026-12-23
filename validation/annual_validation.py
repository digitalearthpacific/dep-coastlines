from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from coastlines.validation import generate_transects
from rasterio.enums import Resampling
from shapely import line_merge
from shapely.geometry import LineString, MultiPoint, Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points
from util import (
    ANNUAL_LINES_OF_DIFFERENCE_FILE,
    S2_VALIDATION_LINES_FILE,
    VALIDATION_LINES_DIR,
    load_coastlines,
    load_coastlines_raster_for_geometry,
)


def load_validation_data():
    files = [
        {
            "path": VALIDATION_LINES_DIR / "guam_vivid_2022_30cm_SK.gpkg",
            # TODO: Get year from metadata (may differ from date of release)
            "year": 2022,
        },
        {
            "path": VALIDATION_LINES_DIR
            / "american_samoa_vivid_2022_30cm_lines_KR.gpkg",
            "year": 2022,
        },
        {
            "path": VALIDATION_LINES_DIR / "american_samoa_vivid_2022_30cm_mw.gpkg",
            "year": 2022,
        },
        {
            "path": VALIDATION_LINES_DIR / "cnmi_vivid_2022_30cm_ELB_110325.gpkg",
            "year": 2022,
        },
        {
            "path": VALIDATION_LINES_DIR
            / "marshall_islands_vivid_2023_30cm_Jesse.gpkg",
            "year": 2023,
        },
        {"path": VALIDATION_LINES_DIR / "WV12DEC13015047.gpkg", "year": 2012},
    ]
    validation_lines = pd.concat(
        [
            gpd.read_file(file["path"])
            .assign(year=file["year"], set_id=Path(file["path"]).stem)
            .to_crs(3832)
            for file in files
        ]
    ).to_crs(3832)

    s2_validation_lines = gpd.read_file(S2_VALIDATION_LINES_FILE)
    return pd.concat([validation_lines, s2_validation_lines])


def shortest_line_from_lines_to_point(point, lines):
    return LineString([p.coords[0] for p in nearest_points(lines, point)])


def line_along_transect(
    transect: BaseGeometry, coastlines: BaseGeometry, validation_lines: BaseGeometry
):
    coastlines_on_transect = transect.intersection(coastlines)
    validation_lines_on_transect = transect.intersection(validation_lines)

    intersections = [coastlines_on_transect, validation_lines_on_transect]
    # Empty, or another geometry type (e.g. a transect running along a line)
    if any(
        geometry.is_empty or not isinstance(geometry, (Point, MultiPoint))
        for geometry in intersections
    ):
        return LineString()

    return LineString(nearest_points(*intersections))


def generate_lines_of_difference(validation_lines, coastlines):
    print(validation_lines.set_id.iloc[0])
    # Join touching pieces, so transects aren't dropped where one piece ends
    coastlines_geom = line_merge(coastlines.geometry.union_all())
    transects = generate_transects(coastlines_geom, interval=30)
    lines = gpd.GeoDataFrame(
        geometry=transects.apply(
            line_along_transect,
            coastlines=coastlines_geom,
            validation_lines=validation_lines.geometry.union_all(),
        ),
        crs=validation_lines.crs,
    )
    lines = lines[~lines.geometry.is_empty]

    coastlines_raster = load_coastlines_raster_for_geometry(
        lines.geometry, validation_lines.year.iloc[0]
    ).rio.reproject(3832, resolution=10, resampling=Resampling.bilinear)

    def direction(line, coastlines_raster):
        return (
            1
            if np.diff(
                coastlines_raster.sel(
                    pd.DataFrame.from_records(
                        line.coords, columns=("x", "y")
                    ).to_xarray(),
                    method="nearest",
                )
            )
            < 0
            else -1
        )

    lines["direction"] = lines.geometry.apply(
        direction, coastlines_raster=coastlines_raster
    )
    lines["length"] = lines.geometry.apply(lambda line: line.length)
    lines["diff"] = lines.direction * lines.length

    return lines


def main():
    validation_lines = load_validation_data()
    all_lines = (
        # pandas 3 drops the grouping columns from each group; add them back
        validation_lines.groupby(["set_id", "year"]).apply(
            lambda lines: generate_lines_of_difference(
                lines.assign(set_id=lines.name[0], year=lines.name[1]),
                load_coastlines(lines, year=lines.name[1]),
            )
        )
        # add set_id back as a column
        .reset_index()
    )
    output_file = ANNUAL_LINES_OF_DIFFERENCE_FILE
    output_file.parent.mkdir(parents=True, exist_ok=True)
    all_lines.to_file(output_file)


if __name__ == "__main__":
    main()

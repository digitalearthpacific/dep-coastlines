"""Set the "certainty" of shorelines and rates of change points by area.

:func:`flag_areas_to_exclude` marks features in the hand-drawn areas in
data/areas_to_exclude.gpkg. :mod:`dep_coastlines.lagoon_identification` uses
:func:`set_certainty` and :func:`split_lines_by_region` to mark features that
face atoll lagoons.
"""

from pathlib import Path
from typing import cast

import geopandas as gpd
import numpy as np
import shapely
from coastlines.vector import region_atttributes
from pandas import Series


def flag_areas_to_exclude(features: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Mark features within the areas in data/areas_to_exclude.gpkg.

    The areas are drawn by hand where coastlines are known to be wrong, such
    as inland water or lava flows. Features in them get the area's reason
    (e.g. "lava") as their "certainty", which replaces any earlier value.
    Lines that cross the edge of an area are split there.

    Args:
        features: Coastlines or rates of change points, with a CRS. The
            index (e.g. "year") is kept.

    Returns:
        The features with "certainty" set within the areas.
    """
    # An empty frame has no bounds to load areas for
    if features.empty:
        return features
    areas = _load_areas_to_exclude(features)
    if areas.empty:
        return features

    if (features.geom_type == "Point").all():
        flagged = label_points_by_region(features, areas, "reason")
    else:
        flagged = split_lines_by_region(features, areas, "reason")
    flagged = set_certainty(flagged, flagged.reason)
    return cast(gpd.GeoDataFrame, flagged.drop(columns="reason"))


def set_certainty(features: gpd.GeoDataFrame, labels: Series) -> gpd.GeoDataFrame:
    """Set "certainty" to `labels` wherever they aren't empty, replacing any
    earlier value. `labels` is matched to `features` by position."""
    has_label = labels.notna().to_numpy()
    features.loc[has_label, "certainty"] = labels.to_numpy()[has_label]
    return features


def split_lines_by_region(
    lines: gpd.GeoDataFrame, regions: gpd.GeoDataFrame, column: str
) -> gpd.GeoDataFrame:
    """Cut lines where they cross region edges, and give each piece the
    `column` value of its region.

    Each line becomes one multi-part line for each region value it crosses,
    plus one for its part outside every region (with `column` empty). The
    index (e.g. an integer year) and the other columns are kept.

    Lines aren't changed except where they are cut at region edges and
    where parts that meet end to end in the same direction are joined (see
    :func:`_merge_pieces_by_feature_and_region`).

    Each part is cut only by the regions it crosses. geopandas' overlay also
    cut every region by every line, which took an hour for Kiribati alone.
    """
    # Parts, numbered by the feature they come from
    parts = lines.geometry.reset_index(drop=True).explode()
    part_lines = parts.to_numpy()
    areas = regions.geometry.to_numpy()
    values = regions[column].to_numpy(dtype=object)

    # Pieces inside each region a part crosses
    line_index, area_index = shapely.STRtree(areas).query(
        part_lines, predicate="intersects"
    )
    inside = shapely.intersection(part_lines[line_index], areas[area_index])
    # Pieces outside every region. Most parts cross only one region, so
    # only the others need their regions joined first.
    crossed = Series(area_index).groupby(line_index).agg(list)
    crossed_areas = np.array(
        [
            areas[found[0]] if len(found) == 1 else shapely.union_all(areas[found])
            for found in crossed
        ],
        dtype=object,
    )
    # Parts that cross no region are kept as they are: cutting them would
    # also split them where they cross themselves
    outside = part_lines.copy()
    outside[crossed.index] = shapely.difference(
        part_lines[crossed.index], crossed_areas
    )

    # Lines only: a part touching a region's edge gives a point
    pieces = gpd.GeoDataFrame(
        {
            "feature": np.concatenate([parts.index[line_index], parts.index]),
            column: np.concatenate(
                [values[area_index], np.full(len(part_lines), None)]
            ),
        },
        geometry=np.concatenate([inside, outside]),
        crs=lines.crs,
    ).explode(ignore_index=True)
    pieces = pieces.loc[(pieces.geom_type == "LineString") & (pieces.length > 0)]
    return _merge_pieces_by_feature_and_region(lines, pieces, column)


def label_points_by_region(
    points: gpd.GeoDataFrame, regions: gpd.GeoDataFrame, column: str
) -> gpd.GeoDataFrame:
    """Give each point the `column` value of the region it is in (empty
    outside every region), with :func:`coastlines.vector.region_atttributes`.
    """
    # rename_col must be given; its default renames the column to False
    labelled = region_atttributes(
        points,
        regions,
        attribute_col=column,
        rename_col=column,  # pyright: ignore[reportArgumentType]
    )
    # region_atttributes returns GeoDataFrames, but isn't annotated
    return cast(gpd.GeoDataFrame, labelled)


def _merge_pieces_by_feature_and_region(
    features: gpd.GeoDataFrame, pieces: gpd.GeoDataFrame, column: str
) -> gpd.GeoDataFrame:
    """Put the pieces cut from `features` back together, as one multi-part
    line for each feature and region value, with the feature's index and
    other columns, and the value as `column`.

    Args:
        features: The lines the pieces were cut from.
        pieces: Lines, with the position of the line they were cut from in
            `features` as "feature", and their region value as `column`.
        column: The name of the region value column.

    The lines are in the features' order, and within each feature sorted by
    value, with the empty value last. Parts that meet end to end, in the
    same direction, are joined into one part. No vertices are added or
    moved, but where parts join their shared end point appears once, and
    repeated points in a row are dropped.
    """
    # multilinestrings needs the pieces sorted by group
    keys = ["feature", column]
    pieces = cast(gpd.GeoDataFrame, pieces.sort_values(keys, na_position="last"))
    group = pieces.groupby(keys, sort=False, dropna=False).ngroup().to_numpy()
    # Directed, so parts keep the direction they were traced in
    merged = shapely.line_merge(
        shapely.multilinestrings(pieces.geometry.to_numpy(), indices=group),
        directed=True,
    )
    # A group joined into one line comes back single-part; make every line
    # multi-part again, so the layer has one geometry type
    lines = shapely.multilinestrings(*shapely.get_parts(merged, return_index=True))
    # The first piece of each group gives its feature and value
    first = pieces.drop_duplicates(keys)
    merged_features = features.iloc[first.feature].assign(
        **{column: first[column].to_numpy()}
    )
    return cast(gpd.GeoDataFrame, merged_features.set_geometry(lines, crs=features.crs))


def _load_areas_to_exclude(features: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Load the areas to exclude that overlap the bounds of `features`."""
    assert features.crs is not None
    # Relative to the repository, so this works from any directory
    areas_file = Path(__file__).parents[1] / "data" / "areas_to_exclude.gpkg"
    # The bounding box is reprojected to the file's CRS by geopandas
    areas = gpd.read_file(areas_file, bbox=features, columns=["reason"])
    _check_areas_to_exclude(areas)
    return areas.to_crs(features.crs)


def _check_areas_to_exclude(areas: gpd.GeoDataFrame) -> None:
    """Raise an error for areas that would be missed or counted twice.

    Raises:
        ValueError: If an area has no reason, or areas overlap or touch.
    """
    if (areas.reason.isna() | (areas.reason.str.strip() == "")).any():
        raise ValueError("every area in areas_to_exclude.gpkg needs a reason")
    # Each area intersects itself, so any more matches are overlaps or touches
    if len(areas.sjoin(areas, predicate="intersects")) > len(areas):
        raise ValueError(
            "areas in areas_to_exclude.gpkg overlap or touch; features in "
            "both would be duplicated"
        )

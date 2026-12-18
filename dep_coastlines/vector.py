"""Extract annual coastlines and rates of change from water index mosaics.

:class:`Cleaner` takes the annual mosaics through cloud masking and raster
cleaning (see :mod:`dep_coastlines.raster.cleaning`), traces a coastline for
each year and measures how it moves over time. :func:`calculate_roc_stats`
adds summary statistics to the rates of change, after the per-tile outputs
are merged.
"""

from functools import partial
from pathlib import Path
from typing import cast

import fsspec
import geohash
import geopandas as gpd
import numpy as np
import shapely
from coastlines.vector import (
    all_time_stats,
    annual_movements,
    calculate_regressions,
    certainty_masking,
    contour_certainty,
    region_atttributes,
)
from dea_tools.spatial import subpixel_contours
from dep_tools.processors import Processor
from dep_tools.task import NoOutputError
from joblib import load
from pandas import DataFrame, Series
from shapely import box
from xarray import DataArray, Dataset

from dep_coastlines.cloud_model.predictor import ModelPredictor
from dep_coastlines.config import (
    CLOUD_MODEL_URL,
    HTTPS_PREFIX,
    MINIMUM_VALID_OBSERVATIONS,
    OUTPUT_CRS,
)
from dep_coastlines.raster.cleaning import (
    fill_with_nearby_dates,
    mask_to_coastal_zone,
    prepare_water_index,
    water_index_medians,
)


class Cleaner(Processor):
    send_area_to_processor = False

    def __init__(
        self,
        water_index: str = "twndwi",
        model_file: Path | str | None = CLOUD_MODEL_URL,
    ):
        """Initialize a :class:`Processor` to clean mosaics and derive coastlines.

        Args:
            water_index: The name of the water index variable to use.
            model_file: An optional local path or URL of a fitted cloud model,
                used to perform cloud masking on the annual mosaics.
        """
        super().__init__()
        self.water_index_name = water_index
        self.model = (
            ModelPredictor(_load_model(model_file)) if model_file is not None else None
        )

    # The dep_tools base method is unannotated, so pyright infers it returns None
    def process(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, input_data: Dataset | list[Dataset]
    ) -> tuple[Dataset, gpd.GeoDataFrame, gpd.GeoDataFrame | None]:
        """Clean the input mosaics and perform coastline extraction.

        Args:
            input_data: An :class:`xarray.Dataset`, or a list of them with
                the annual mosaics first, with coordinates "x", "y" and
                "year" and (minimally) the variable named by `water_index`,
                `<water_index>_mad`, `count`, `nirwi`, `mndwi`, & `ndwi`.
                It also must contain any variables used in the model
                contained in `model_file`.

        Returns:
            A tuple containing the (masked) water index, coastlines, and
            rates of change points.

        Raises:
            NoOutputError: If there is determined to be no land in the area.
        """
        # Apply cloud mask
        if self.model is not None:
            output = self.model.apply_mask(input_data)
        else:
            # Without the model, only the annual mosaics are used
            output = input_data[0] if isinstance(input_data, list) else input_data

        # Fill missing data
        output = fill_with_nearby_dates(output)

        # Remove variables we no longer need and load data into memory.
        variation_var = self.water_index_name + "_mad"
        variables_to_keep = [
            self.water_index_name,
            variation_var,
            "count",
            "ndwi",
            "mndwi",
            "nirwi",
        ]
        output = output[variables_to_keep].compute()

        # Only the medians of the other water indices are used, so drop them
        # to free memory for the steps below
        medians = water_index_medians(output)
        output = output.drop_vars(list(medians.data_vars))

        water_index = prepare_water_index(output[self.water_index_name])
        water_index = mask_to_coastal_zone(water_index, medians)

        coastlines = extract_coastlines(
            water_index, output.rename({variation_var: "stdev"})
        )

        roc_points = calculate_rates_of_change(
            contours=coastlines,
            water_index=output[self.water_index_name],
            water_index_name=self.water_index_name,
        )

        coastlines, roc_points = add_attributes(coastlines, roc_points)

        water_index["year"] = water_index.year.astype(str)
        water_index = water_index.to_dataset("year")
        return (
            water_index,
            coastlines,
            roc_points,
        )


def _load_model(model_file: Path | str):
    """Load a fitted cloud model from a local path or URL.

    Raises:
        FileNotFoundError: If there is no model at `model_file`.
    """
    try:
        with fsspec.open(str(model_file), "rb") as file:
            return load(file)
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"No cloud model at {model_file}. Each release needs its own "
            "model, fitted by scripts/cloud_model/fit_model.py once the "
            "mosaics are made. The coastlines workflow runs it first."
        ) from error


def extract_coastlines(water_index: DataArray, mosaics: Dataset) -> gpd.GeoDataFrame:
    """Trace a coastline for each year and add certainty attributes.

    Args:
        water_index: The masked water index, with dims x, y & year. The
            coastline is where it crosses zero.
        mosaics: Mosaics with the variables `stdev` (the variation of the
            water index) and `count`, used to flag uncertain coastlines.

    Returns:
        Coastlines with a "year" and "certainty" column.

    Raises:
        NoOutputError: If no coastlines are found.
    """
    coastlines = subpixel_contours(
        water_index,
        dim="year",
        min_vertices=5,
    )

    if len(coastlines) == 0:
        raise NoOutputError("no coastlines created; water index may be empty")

    certainty_masks = certainty_masking(mosaics, stdev_threshold=0.3)
    # pandas types set_index and reset_index as returning a DataFrame
    return cast(
        gpd.GeoDataFrame,
        contour_certainty(coastlines.set_index("year"), certainty_masks).reset_index(),
    )


def calculate_rates_of_change(
    contours: gpd.GeoDataFrame,
    water_index: DataArray,
    water_index_name: str,
) -> gpd.GeoDataFrame:
    """Calculate rates of change points for the given contours.

    This is a wrapper around :func:`coastlines.annual_movements`. The most
    recent year in the water_index "year" is passed as the baseline year.

    Args:
        contours: Coastlines for all years.
        water_index: The water index used to derive coastlines. This is used
            to determine directionality of rates of change points.
        water_index_name: The name of the water index.

    Returns:
        Rates of change points.

    """
    # annual_movements selects the baseline year as an int
    water_index["year"] = water_index.year.astype(int)
    # Years are strings from Cleaner, but ints when read from a GeoPackage
    # (e.g. in validation). The baseline year lookup needs strings.
    contours.year = contours.year.astype(str)
    contours = contours.set_index("year")  # pyright: ignore[reportAssignmentType]

    baseline_year = str(contours.index.astype(int).max())
    # Define points at 30-m intervals
    points_gdf = points_on_line(contours, baseline_year, distance=30)
    if points_gdf is not None and len(points_gdf) > 0:
        points_gdf = annual_movements(
            points_gdf,
            contours,
            water_index.to_dataset(name=water_index_name),
            baseline_year,
            water_index_name,
            max_valid_dist=5000,
        )
    # Summary statistics and certainty are calculated after the continental
    # merge, see calculate_roc_stats
    points_gdf = calculate_regressions(points_gdf)

    # Generate a geohash UID for each point and set as index
    uids = (
        points_gdf.geometry.to_crs("EPSG:4326")
        .apply(lambda x: geohash.encode(x.y, x.x, precision=10))
        .rename("uid")
    )
    points_gdf.index = uids
    return points_gdf


def add_attributes(
    coastlines: gpd.GeoDataFrame, roc_points: gpd.GeoDataFrame
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Add other attributes to coastlines and rates of change points.

    Currently the only attribute added is the three-letter country code
    for the economic exclusion zone within which the feature falls.
    """
    eez = gpd.read_file(f"{HTTPS_PREFIX}/aoi/country_boundary_eez.gpkg")
    assert coastlines.crs is not None
    min_x, min_y, max_x, max_y = coastlines.buffer(250).to_crs(OUTPUT_CRS).total_bounds
    these_areas = (
        eez.to_crs(OUTPUT_CRS)
        .clip(box(min_x, min_y, max_x, max_y))
        .to_crs(coastlines.crs)
    )
    add_eez_territory = partial(
        region_atttributes,
        region_gdf=these_areas,
        attribute_col="ISO_Ter1",
        rename_col="eez_territory",  # pyright: ignore[reportArgumentType]
    )
    output_coastlines = add_eez_territory(coastlines.set_index("year"))
    output_roc_points = add_eez_territory(roc_points)
    # region_atttributes returns GeoDataFrames, but isn't annotated
    return cast(
        tuple[gpd.GeoDataFrame, gpd.GeoDataFrame],
        (output_coastlines, output_roc_points),
    )


def calculate_roc_stats(
    ratesofchange: DataFrame,
    initial_year: int,
    minimum_valid_observations: int = MINIMUM_VALID_OBSERVATIONS,
) -> DataFrame:
    """Calculate rates of change statistics and certainty.

    The continental merge runs this on all points at once, so that every
    point is judged against the full set of years. It can also be run on
    any rates of change points, e.g. for validation.

    Args:
        ratesofchange: Rates of change points, as from
            :func:`calculate_rates_of_change`.
        initial_year: The first year of data, used as the base year for
            net shoreline movement.
        minimum_valid_observations: The number of years a point needs valid
            observations for to be marked "good".

    Returns:
        The points with statistics and a "certainty" column added.
    """
    stats_list = ["valid_obs", "valid_span", "sce", "nsm", "max_year", "min_year"]
    ratesofchange[stats_list] = ratesofchange.apply(
        lambda x: all_time_stats(x, initial_year=initial_year), axis=1
    )
    ratesofchange["certainty"] = "good"
    ratesofchange.loc[ratesofchange.rate_time.abs() > 200, "certainty"] = (
        "extreme value (> 200 m)"
    )
    ratesofchange.loc[ratesofchange.angle_std > 30, "certainty"] = (
        "high angular variability"
    )
    ratesofchange.loc[
        ratesofchange.valid_obs < minimum_valid_observations, "certainty"
    ] = "insufficient observations"
    return ratesofchange


def points_on_line(
    gdf: gpd.GeoDataFrame, index, distance: int = 30
) -> gpd.GeoDataFrame:
    """Points every `distance` metres along the lines at `index`, joined into
    one line.

    Gives the same points as :func:`coastlines.vector.points_on_line`, which
    measures each point from the start of the joined line. That took about
    18 ms a point over all the Pacific's shorelines (39 minutes for the 1 km
    hotspots). This finds each point's part first and measures only along it.

    Args:
        gdf: Lines, indexed by e.g. year.
        index: The index value of the lines to use.
        distance: The spacing of the points, in the units of the CRS.
    """
    line = gdf.loc[[index]].geometry.union_all()
    parts = shapely.get_parts(line)
    lengths = shapely.length(parts)
    ends = np.cumsum(lengths)
    starts = ends - lengths
    distances = np.arange(0, int(line.length), distance)
    # The part each distance falls in; one at the very end is on the last part
    part = np.minimum(np.searchsorted(ends, distances, side="right"), len(parts) - 1)
    points = shapely.line_interpolate_point(parts[part], distances - starts[part])
    return gpd.GeoDataFrame(geometry=points, crs=gdf.crs)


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

    flagged = join_regions(features, areas, "reason")
    flagged = set_certainty(flagged, flagged.reason)
    return cast(gpd.GeoDataFrame, flagged.drop(columns="reason"))


def set_certainty(features: gpd.GeoDataFrame, labels: Series) -> gpd.GeoDataFrame:
    """Set "certainty" to `labels` wherever they aren't empty, replacing any
    earlier value. `labels` is matched to `features` by position."""
    has_label = labels.notna().to_numpy()
    features.loc[has_label, "certainty"] = labels.to_numpy()[has_label]
    return features


def join_regions(
    features: gpd.GeoDataFrame, regions: gpd.GeoDataFrame, column: str
) -> gpd.GeoDataFrame:
    """Add `column` of the region each feature is in, splitting lines at
    region edges.

    Points are joined with :func:`coastlines.vector.region_atttributes`.
    Lines are split into one multi-part line for each feature and region
    value, plus one for the part outside every region (with `column` empty).
    The index (e.g. an integer year) and the other columns are kept.

    Lines aren't changed except where they are cut at region edges and
    where parts that meet end to end in the same direction are joined (see
    :func:`_join_pieces`).
    """
    if features.geom_type.iloc[0] != "Point":
        return _split_lines(features, regions, column)
    # rename_col must be given; its default renames the column to False
    joined = region_atttributes(
        features,
        regions,
        attribute_col=column,
        rename_col=column,  # pyright: ignore[reportArgumentType]
    )
    # region_atttributes returns GeoDataFrames, but isn't annotated
    return cast(gpd.GeoDataFrame, joined)


def _split_lines(
    features: gpd.GeoDataFrame, regions: gpd.GeoDataFrame, column: str
) -> gpd.GeoDataFrame:
    """The lines of :func:`join_regions`.

    Each part is cut only by the regions it crosses. geopandas' overlay also
    cut every region by every line, which took an hour for Kiribati alone.
    """
    # Parts, numbered by the feature they come from
    parts = features.geometry.reset_index(drop=True).explode()
    rows = parts.index.to_numpy()
    lines = parts.to_numpy()
    areas = regions.geometry.to_numpy()
    values = regions[column].to_numpy(dtype=object)

    # Pieces inside each region a part crosses
    line_index, area_index = shapely.STRtree(areas).query(lines, predicate="intersects")
    inside = shapely.intersection(lines[line_index], areas[area_index])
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
    outside = lines.copy()
    outside[crossed.index] = shapely.difference(lines[crossed.index], crossed_areas)

    # Lines only: a part touching a region's edge gives a point
    pieces, piece_index = shapely.get_parts(
        np.concatenate([inside, outside]), return_index=True
    )
    piece_rows = np.concatenate([rows[line_index], rows])[piece_index]
    piece_values = np.concatenate([values[area_index], np.full(len(lines), None)])
    piece_values = piece_values[piece_index]
    is_line = (shapely.get_type_id(pieces) == 1) & (shapely.length(pieces) > 0)
    return _join_pieces(
        features, pieces[is_line], piece_rows[is_line], piece_values[is_line], column
    )


def _join_pieces(
    features: gpd.GeoDataFrame,
    pieces: np.ndarray,
    rows: np.ndarray,
    values: np.ndarray,
    column: str,
) -> gpd.GeoDataFrame:
    """One multi-part line for each feature (by position in `features`) and
    value, with the feature's index and other columns, and the value as
    `column`, in the features' order.

    Parts that meet end to end, in the same direction, are joined into one
    part. No vertices are added or moved, but where parts join their shared
    end point appears once, and repeated points in a row are dropped.
    """
    # Number the groups in the features' order
    by_row = np.argsort(rows, kind="stable")
    keys = DataFrame(dict(row=rows[by_row], value=values[by_row]))
    numbers = keys.groupby(["row", "value"], dropna=False, sort=False).ngroup()
    # multilinestrings needs the pieces sorted by group
    by_group = np.argsort(numbers.to_numpy(), kind="stable")
    order = by_row[by_group]
    group = numbers.to_numpy()[by_group]
    # Directed, so parts keep the direction they were traced in
    merged = shapely.line_merge(
        shapely.multilinestrings(pieces[order], indices=group), directed=True
    )
    # A group joined into one line comes back single-part; make every line
    # multi-part again, so the layer has one geometry type
    parts, line_index = shapely.get_parts(merged, return_index=True)
    lines = shapely.multilinestrings(parts, indices=line_index)
    # The first piece of each group gives its feature and value
    first = order[np.unique(group, return_index=True)[1]]
    joined = features.iloc[rows[first]].assign(**{column: values[first]})
    return cast(gpd.GeoDataFrame, joined.set_geometry(lines, crs=features.crs))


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

#!/usr/bin/env python
# coding: utf-8

# This code combines individual datasets into continental DE Pacific
# Coastlines layers:
#
#     * Combines output shorelines and rates of change statistics point
#       vectors into single continental datasets
#     * Aggregates this data to produce moving window hotspot datasets
#       that summarise coastal change at regional and continental scale.
#     * Writes outputs to GeoPackage and zipped shapefiles
#
# Code adapted from
# https://github.com/digitalearthafrica/deafrica-coastlines/blob/main/coastlines/continental.py
# by Jesse Anderson for Digital Earth Pacific.
# Original authors: Robbi Bishop-Taylor, Alex Leith, Indiphile Ngqambuza
# Major changes:
#    * Read and write to s3
#    * Create pmtiles output using tippecanoe
#

import os
import subprocess
import sys
from pathlib import Path
from typing import cast

import click
import fiona
import geohash as gh
import geopandas as gpd
import pandas as pd
import rustac
from coastlines.utils import configure_logging
from coastlines.vector import (
    change_regress,
    vector_schema,
)
from dep_tools.utils import shift_negative_longitudes
from pyogrio.errors import DataSourceError
from s3fs import S3FileSystem
from shapely.geometry import LineString, MultiLineString
from shapely.geometry.base import BaseGeometry
from shapely.geometry.point import Point

from dep_coastlines.common import (
    coastlineItemPath,
    continental_gpkg,
    continental_output_dir,
    continental_s3_folder,
)
from dep_coastlines.config import (
    HTTPS_PREFIX,
    VECTOR_DATASET_ID,
    VECTOR_DATETIME,
    VECTOR_END_YEAR,
    VECTOR_START_YEAR,
    VECTOR_VERSION,
)
from dep_coastlines.io.source_items import combine_source_items
from dep_coastlines.lagoon_identification import (
    download_mcrmp,
    flag_lagoon_shorelines,
    flag_lagoon_side,
    load_atolls,
)
from dep_coastlines.styles import STYLES_FILE, shoreline_styles
from dep_coastlines.vector import (
    calculate_roc_stats,
    flag_areas_to_exclude,
    points_on_line,
)


def wms_fields(gdf):
    """
    Calculates several addition fields required
    for the WMS/TerriaJS Coastlines visualisation.

    Parameters:
    -----------
    gdf : geopandas.GeoDataFrame
        The input rate of change points vector dataset.

    Returns:
    --------
    A `pandas.DataFrame` containing additional fields
    with a "wms_*" prefix.
    """

    return pd.DataFrame(
        dict(
            wms_abs=gdf.rate_time.abs(),
            wms_conf=gdf.se_time * 1.96,
            wms_grew=gdf.rate_time < 0,
            wms_retr=gdf.rate_time > 0,
            wms_sig=gdf.sig_time <= 0.01,
            wms_good=gdf.certainty == "good",
        )
    )


@click.command()
@click.option(
    "--vector-version",
    type=str,
    required=True,
    default=VECTOR_VERSION,
    help="A unique string proving a name that was used "
    "for output vector directories and files. This is used "
    "to identify the tiled annual shoreline and rates of "
    "change layers that will be combined into continental-"
    "scale layers.",
)
@click.option(
    "--continental-version",
    type=str,
    help="A unique string proving a name that will be used "
    "for output continental-scale layers. This allows "
    "multiple versions of continental-scale layers to be "
    "generated from the same input vector data, e.g. for "
    "testing different hotspot of coastal change summary "
    "layers. If not provided, this will default to the "
    'string provided to "--vector-version".',
)
@click.option(
    "--skip-merge",
    is_flag=True,
    default=False,
    help="Skip the slow S3 merge steps for shorelines and rates of "
    "change. Assumes a previous run on this machine merged them.",
)
@click.option(
    "--hotspots/--no-hotspots",
    is_flag=True,
    default=True,
    help="Whether to generate continental-scale hotspots of "
    "coastal change summary layer.",
)
@click.option(
    "--hotspots-radius",
    default=[15000, 5000, 1000],
    multiple=True,
    help="The distance (in metres) used to generate coastal "
    "change hotspots summary layers. This controls the spacing "
    "of each summary point, and the radius used to aggregate "
    "rates of change statistics around each point. "
    "The default generates three hotspot layers with radii "
    "15000 m, 5000 m and 1000 m. To specify multiple custom "
    "radii, repeat this argument, e.g. "
    "`--hotspots-radius 1000 --hotspots-radius 5000`.",
)
@click.option(
    "--baseline-year",
    type=int,
    default=VECTOR_END_YEAR,
    help="The annual shoreline used to generate the hotspot "
    "summary points. This is typically the most recent "
    "annual shoreline in the dataset.",
)
@click.option(
    "--include-styles/--no-include-styles",
    is_flag=True,
    default=True,
    help="Set this to indicate whether to include styles " "in output Geopackage file.",
)
@click.option(
    "--include-tiles/--no-include-tiles",
    is_flag=True,
    default=True,
    help="Set this to indicate whether to produce tiles.",
)
@click.option(
    "--mcrmp-dir",
    type=click.Path(path_type=Path),
    default="data/mcrmp",
    help="Where the MCRMP atoll maps are downloaded to, if they aren't "
    "there already. Used to flag features facing atoll lagoons.",
)
def continental_cli(
    vector_version,
    continental_version,
    skip_merge,
    hotspots,
    hotspots_radius,
    baseline_year,
    include_styles,
    include_tiles,
    mcrmp_dir,
):
    log = configure_logging("Continental layers and hotspots generation")

    # If no continental version is provided, copy this from vector
    # version
    if continental_version is None:
        continental_version = vector_version
    output_dir = continental_output_dir(continental_version)
    output_dir.mkdir(exist_ok=True, parents=True)
    log.info(f"Writing data to {output_dir}")

    # Output path for geopackage and zipped shapefiles
    OUTPUT_GPKG = continental_gpkg(continental_version)
    OUTPUT_SHPS = OUTPUT_GPKG.with_suffix(".shp.zip")
    # The merged shorelines before they are flagged, so a --skip-merge rerun
    # flags them afresh. Kept outside output_dir, which is uploaded.
    MERGED_SHORELINES_GPKG = Path(
        f"data/interim/continental/{continental_version}/shorelines_merged.gpkg"
    )

    #################
    # Merge vectors #
    #################

    if not skip_merge:

        def input_paths(vector_version):
            vectorItemPath = coastlineItemPath(
                dataset_id=VECTOR_DATASET_ID,
                version=vector_version,
                time=VECTOR_DATETIME,
            )
            fs = S3FileSystem(anon=False)

            def tile_urls(suffix):
                """Find the URLs of all tile files ending in `suffix`."""
                # glob gives a list of paths unless detail=True
                paths = cast(
                    list[str],
                    fs.glob(
                        f"{vectorItemPath.bucket}/{vectorItemPath._folder_prefix}/**/*{vectorItemPath.time}{suffix}"
                    ),
                )
                return [f"{HTTPS_PREFIX}/{path.split('/',1)[1]}" for path in paths]

            def vsicurl_paths(suffix):
                """Find all tile GeoPackages ending in `suffix` as GDAL paths."""
                return " ".join(
                    f"'/vsicurl?max_retry=3&url={url}'" for url in tile_urls(suffix)
                )

            shoreline_paths = vsicurl_paths(".gpkg")
            ratesofchange_paths = vsicurl_paths("_roc.gpkg")
            source_items_urls = tile_urls("_source-items.parquet")
            return shoreline_paths, ratesofchange_paths, source_items_urls

        # Setup input and output file paths
        shoreline_paths, ratesofchange_paths, source_items_urls = input_paths(
            vector_version
        )

        log.info(f"Found {len(shoreline_paths.split())} shoreline files to merge")
        log.info(
            f"Found {len(ratesofchange_paths.split())} rates of change files to merge"
        )

        # If shapefile zip exists, delete it first
        if OUTPUT_SHPS.exists():
            OUTPUT_SHPS.unlink()

        # Combine annual shorelines into a single continental layer
        from tempfile import NamedTemporaryFile

        TMP_GPKG = NamedTemporaryFile(suffix=".gpkg").name
        os.system(
            f"ogrmerge.py -o "
            f"{TMP_GPKG} {shoreline_paths} "
            f"-single -overwrite_ds -t_srs epsg:3832 "
            f"-nln shorelines_annual"
        )
        MERGED_SHORELINES_GPKG.parent.mkdir(exist_ok=True, parents=True)
        os.system(
            f"ogr2ogr -overwrite {MERGED_SHORELINES_GPKG} {TMP_GPKG} "
            f"-dialect sqlite -nln shorelines_annual "
            f'-sql "select * from shorelines_annual order by year"'
        )
        log.info("Merging annual shorelines complete")

        # Combine rates of change stats points into single continental layer.
        # This starts a new GeoPackage; the shorelines are added once flagged.
        os.system(
            f"ogrmerge.py "
            f"-o {OUTPUT_GPKG} {ratesofchange_paths} "
            f"-single -overwrite_ds -t_srs epsg:3832 "
            f"-nln rates_of_change"
        )
        log.info("Merging rates of change points complete")

        write_continental_source_items(
            source_items_urls,
            OUTPUT_GPKG.with_name(f"{OUTPUT_GPKG.stem}_source-items.parquet"),
            log,
        )

    else:
        log.info("Skipping merge steps, using existing GeoPackage")

    ################################
    # Load GeoPackage vector data  #
    ################################

    log.info("Loading continental vector data from GeoPackage")
    try:
        ratesofchange_gdf = gpd.read_file(
            OUTPUT_GPKG, layer="rates_of_change", engine="pyogrio", use_arrow=True
        ).set_index("uid")

        ratesofchange_gdf = calculate_roc_stats(
            ratesofchange_gdf,
            initial_year=VECTOR_START_YEAR,
        )

        shorelines_gdf = gpd.read_file(
            MERGED_SHORELINES_GPKG,
            layer="shorelines_annual",
            engine="pyogrio",
            use_arrow=True,
        ).set_index("year")

    except (DataSourceError, ValueError):
        raise FileNotFoundError(
            "Continental-scale annual shoreline and rates of "
            "change layers are required. Run without --skip-merge first."
        )

    download_mcrmp(mcrmp_dir)
    ratesofchange_gdf = flag_lagoon_side(ratesofchange_gdf, load_atolls(mcrmp_dir))
    shorelines_gdf = flag_lagoon_shorelines(shorelines_gdf, ratesofchange_gdf)
    # After the lagoon flags, so hand-drawn reasons replace them
    ratesofchange_gdf = flag_areas_to_exclude(ratesofchange_gdf)
    shorelines_gdf = flag_areas_to_exclude(shorelines_gdf)

    # Save the flags (and the statistics) to the GeoPackage, which (and the
    # tiles made from it) otherwise has only the merged rates of change
    ratesofchange_gdf.to_file(
        OUTPUT_GPKG, layer="rates_of_change", engine="pyogrio", use_arrow=True
    )
    # Sorted by year, as the merge writes them
    shorelines_gdf.sort_index().to_file(
        OUTPUT_GPKG, layer="shorelines_annual", engine="pyogrio", use_arrow=True
    )

    #####################
    # Generate hotspots #
    #####################

    # Generate hotspot points that provide regional/continental summary
    # of hotspots of coastal erosion and growth
    if hotspots:
        log.info("Generating continental hotspots")

        ######################
        # Calculate hotspots #
        ######################

        for i, radius in enumerate(hotspots_radius):
            # Extract hotspot points
            log.info(f"Calculating {radius} m hotspots")
            hotspots_gdf = points_on_line(
                shorelines_gdf,
                index=baseline_year,
                distance=int(radius / 2),
            )

            # Create polygon windows by buffering points
            buffered_gdf = hotspots_gdf[["geometry"]].copy()
            buffered_gdf["geometry"] = buffered_gdf.buffer(radius)

            # Spatial join rate of change points to each polygon
            hotspot_grouped = (
                ratesofchange_gdf.loc[
                    ratesofchange_gdf.certainty == "good",
                    ratesofchange_gdf.columns.str.contains("dist_|geometry"),
                ]
                .sjoin(buffered_gdf, predicate="within")
                .drop(columns=["geometry"])
                .groupby("index_right")
            )

            # Aggregate/summarise values by taking median of all points
            # within each buffered polygon
            hotspot_values = hotspot_grouped.median().round(2)

            # Extract year from distance columns (remove "dist_")
            x_years = hotspot_values.columns.str.replace("dist_", "").astype(int)

            # Compute coastal change rates by linearly regressing annual
            # movements vs. time
            rate_out = hotspot_values.apply(
                lambda row: change_regress(
                    y_vals=row.values.astype(float), x_vals=x_years, x_labels=x_years
                ),
                axis=1,
            )

            # Add rates of change back into dataframe
            hotspot_values[
                ["rate_time", "incpt_time", "sig_time", "se_time", "outl_time"]
            ] = rate_out

            # Join aggregated values back to hotspot points after
            # dropping unused columns (regression intercept)
            hotspots_gdf = hotspots_gdf.join(hotspot_values.drop("incpt_time", axis=1))

            # Add hotspots radius attribute column
            hotspots_gdf["radius_m"] = radius

            # Initialise certainty column with good values
            hotspots_gdf["certainty"] = "good"

            # Identify any points with insufficient observations and flag these as
            # uncertain. We can obtain a sensible threshold by dividing the
            # hotspots radius by 30 m along-shore rates of change point distance)
            hotspots_gdf["n"] = hotspot_grouped.size()
            hotspots_gdf["n"] = hotspots_gdf["n"].fillna(0)
            hotspots_gdf.loc[hotspots_gdf.n < (radius / 30), "certainty"] = (
                "insufficient points"
            )

            # Generate a geohash UID for each point and set as index
            uids = (
                hotspots_gdf.geometry.to_crs("EPSG:4326")
                .apply(lambda x: gh.encode(x.y, x.x, precision=11))
                .rename("uid")
            )
            hotspots_gdf = hotspots_gdf.set_index(uids)

            # Export hotspots to file, incrementing name for each layer
            try:
                # Export to geopackage
                layer_name = f"hotspots_zoom_{range(0, 10)[i + 1]}"
                hotspots_gdf.to_file(
                    OUTPUT_GPKG,
                    layer=layer_name,
                    schema={
                        "properties": vector_schema(hotspots_gdf),
                        "geometry": "Point",
                    },
                    engine="fiona",  # needed for schema to work
                )

                # Add additional WMS fields and add to shapefile
                hotspots_gdf = pd.concat(
                    [hotspots_gdf, wms_fields(gdf=hotspots_gdf)], axis=1
                )
                hotspots_gdf.to_file(
                    OUTPUT_SHPS,
                    layer=f"coastlines_{continental_version}_{layer_name}",
                    schema={
                        "properties": vector_schema(hotspots_gdf),
                        "geometry": "Point",
                    },
                    engine="fiona",
                )

            except ValueError as e:
                log.exception(f"Failed to generate hotspots with error: {e}")
                sys.exit(1)

        log.info("Writing hotspots complete")

    else:
        log.info("Not writing hotspots...")

    ############################
    # Export zipped shapefiles #
    ############################

    # Add rates of change points to shapefile zip
    ratesofchange_shp = pd.concat(
        [ratesofchange_gdf, wms_fields(gdf=ratesofchange_gdf)], axis=1
    )

    ratesofchange_shp.to_file(
        OUTPUT_SHPS,
        layer=f"coastlines_{continental_version}_rates_of_change",
        schema={
            "properties": shapefile_schema(ratesofchange_shp),
            "geometry": "Point",
        },
        engine="fiona",
    )

    log.info("Writing rates of change points to zipped shapefiles complete")

    # Add annual shorelines to shapefile zip
    shorelines_gdf.to_file(
        OUTPUT_SHPS,
        layer=f"coastlines_{continental_version}_shorelines_annual",
        schema={
            "properties": shapefile_schema(shorelines_gdf),
            "geometry": ["MultiLineString", "LineString"],
        },
        engine="fiona",
    )

    log.info("Writing annual shorelines to zipped shapefiles complete")

    #########################
    # Add GeoPackage styles #
    #########################

    if include_styles:
        styles = shoreline_styles(
            gpd.read_file(STYLES_FILE),
            range(VECTOR_START_YEAR, VECTOR_END_YEAR + 1),
        )
        # Need to add fake geometry to write to a geopackage. This appears
        # to be due to a recent change in geopandas.
        styles_gpdf = gpd.GeoDataFrame(
            styles, geometry=[Point(0, 0) for _ in range(len(styles))], crs=3832
        )
        styles_gpdf.to_file(OUTPUT_GPKG, layer="layer_styles")
        log.info("Writing styles to GeoPackage file complete")

    else:
        log.info("Not writing styles to GeoPackage")

    if include_tiles:
        log.info("Generating tiles with tippecanoe")
        OUTPUT_TILES = OUTPUT_GPKG.with_suffix(".pmtiles")
        build_tiles(OUTPUT_GPKG, OUTPUT_TILES)

    upload_dir(output_dir, continental_version)


def shapefile_schema(gdf: pd.DataFrame) -> dict[str, str]:
    """The shapefile field types of `gdf`, as from `vector_schema`.

    `vector_schema` makes any column it doesn't know a float, which writes
    text as 0. Text columns it doesn't know are written as text instead.
    """
    schema = vector_schema(gdf)
    text_columns = gdf.reset_index().select_dtypes(["object", "string"]).columns
    return schema | {
        column: "str"
        for column in text_columns
        if column in schema and schema[column].startswith("float")
    }


def write_continental_source_items(
    tile_urls: list[str], output_file: Path, log
) -> None:
    """Write the Landsat scenes all tiles were made from, without repeats,
    as a stac-geoparquet file.

    Args:
        tile_urls: The URLs of the tiles' lists of Landsat scenes.
        output_file: The file to write.
        log: Records how many scenes were found.
    """
    source_items = combine_source_items(tile_urls)
    log.info(f"Found {len(source_items)} Landsat scenes in {len(tile_urls)} tiles")
    # Remove any list from an earlier run, so it isn't uploaded with these
    # outputs if this run finds none
    output_file.unlink(missing_ok=True)
    # Tiles made before version 0.9 have no lists
    if source_items:
        rustac.write_sync(str(output_file), source_items)


def build_tiles(output_gpkg: Path, output_file: Path) -> None:
    layers = {
        layer_name: gpd.read_file(
            output_gpkg, layer=layer_name, engine="pyogrio", use_arrow=True
        )
        for layer_name in fiona.listlayers(output_gpkg)
        if layer_name != "layer_styles"
    }
    tippecanoe_layers = []
    for name, gdf in layers.items():
        gdf = gdf.to_crs(4326)
        gdf["geometry"] = gdf.geometry.apply(shift_line_longitudes)
        output_geojson_path = output_file.parent / f"{output_file.stem}_{name}.geojson"
        output_pmtile_path = output_file.parent / f"{output_file.stem}_{name}.pmtiles"
        gdf.to_file(output_geojson_path)
        tippecanoe_layers.append(str(output_pmtile_path))
        roc_opts = " -y sig_time -y rate_time -y certainty"
        opts = dict(
            hotspots_zoom_1=f"-B 0 {roc_opts}",
            hotspots_zoom_2=f"-B 4 {roc_opts}",
            hotspots_zoom_3=f"-B 7 {roc_opts}",
            rates_of_change=f"-B 10 {roc_opts} -y se_time",
            shorelines_annual="-y year -y certainty",
        )[name]
        # check=True, as tippecanoe leaves a broken file when it stops early
        subprocess.run(
            f"tippecanoe {opts} -pi -z13 -f -o {output_pmtile_path} "
            f"-L {name}:{output_geojson_path}".split(),
            check=True,
        )

    subprocess.run(
        ["tile-join", "-f", "-pk", "-o", str(output_file), *tippecanoe_layers],
        check=True,
    )


def shift_line_longitudes(geometry: BaseGeometry) -> BaseGeometry:
    """Fix lines across the antimeridian for tiles, ignoring empty parts.

    dep_tools raises an error for a multi-part line with an empty part, which
    would stop the run at its last step. Empty parts have no coordinates, so
    dropping them loses nothing.
    """
    if isinstance(geometry, MultiLineString):
        geometry = MultiLineString(
            [part for part in geometry.geoms if not part.is_empty]
        )
    # dep_tools types this for lines, but the hotspot points pass through it too
    return shift_negative_longitudes(cast(LineString | MultiLineString, geometry))


def upload_dir(local_dir, version):
    s3 = S3FileSystem()
    s3_path = f"{continental_s3_folder(version)}/"
    s3.put(local_dir, s3_path, recursive=True)


if __name__ == "__main__":
    continental_cli()

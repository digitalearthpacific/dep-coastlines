"""Identify which rates of change points face an atoll's lagoon and which face
the ocean.

Lagoon tides lag and aren't accurately represented by the tidal models.
This does not completely invalidate the data for lagoon-side land but
it does reduce certainty.

Lagoons, ocean and islets come from the MCRMP atoll maps (Andréfouët et al.
2023), downloaded by :func:`download_mcrmp`. Land and water come from the
coastlines water index of every tile covering an atoll, so each atoll is done
in one piece. For each point near an atoll:

1. Find its shortest path through water to the lagoon, and to the ocean. Both
   start SHRINK_M inside their water, so neither starts at the shore.
2. If one path passes through the other water (e.g. the way to the ocean goes
   through the lagoon), the point faces the water passed through.
3. If one path passes through a gap between islets, it has crossed the atoll
   rim, so the point faces the other water.
4. Otherwise, the point faces the side whose path turns less. If the turns are
   within MIN_TURN_DIFFERENCE_DEGREES of each other, the shorter path decides.
5. Ambiguous points take the side of the points near them, if they agree.

Points and shorelines facing the lagoon, or whose side stays ambiguous, get a
low certainty (see SIDE_CERTAINTY).
"""

import json
import warnings
import zipfile
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import cast
from urllib.error import HTTPError
from urllib.request import urlopen

import geopandas as gpd
import numpy as np
import odc.stac
import pandas as pd
import shapely
import xarray as xr
from odc.geo.geobox import GeoBox
from odc.geo.geom import Geometry
from pystac import Item
from rasterio.features import rasterize
from rasterio.transform import rowcol
from scipy.ndimage import binary_closing, distance_transform_edt
from skimage.draw import line
from skimage.graph import MCP_Geometric
from skimage.morphology import disk

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.config import (
    HTTPS_PREFIX,
    OUTPUT_CRS,
    VECTOR_DATASET_ID,
    VECTOR_DATETIME,
    VECTOR_VERSION,
)
from dep_coastlines.grid import buffered_grid
from dep_coastlines.vector import join_regions, set_certainty

MCRMP_SERVER = "https://dataverse.ird.fr"
"""str: The Dataverse server the MCRMP atoll maps are downloaded from."""

SIDE_CERTAINTY = {"lagoon": "lagoon side", "ambiguous": "unclear side"}
"""dict: The certainty given to features by their side. Features whose side
is unclear are as uncertain as lagoon ones."""

PIXEL_M = 30
"""int: The size of a water index pixel, in metres."""
NEAR_ATOLL_M = 200
"""int: Points further than this from every atoll (e.g. on high islands) are
not labelled."""
OCEAN_MARGIN_M = 1000
"""int: How far past an atoll's outline its water index is loaded, so the
ocean has room to start SHRINK_M from the outline."""
SHRINK_M = 200
"""int: How far inside the lagoon and ocean the paths end."""
MAX_GAP_M = 500
"""int: Gaps between islets up to this wide are part of the atoll rim."""
MIN_TURN_DIFFERENCE_DEGREES = 30
"""int: Paths whose turns differ by less than this are too close to call."""
FILL_M = 75
"""int: Ambiguous points take the side of the points this near them, if they
agree. Points are about 30 m apart along a shoreline."""
SHORELINE_ZONE_M = 300
"""int: Shorelines further than this from every labelled point are not
labelled."""


def flag_lagoon_side(
    points: gpd.GeoDataFrame, atolls: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Label which water each point near an atoll faces.

    Args:
        points: Rates of change points, with a CRS.
        atolls: The atoll parts, from :func:`load_atolls`.

    Returns:
        The points with a "side" column ("lagoon", "ocean" or "ambiguous", and
        empty away from atolls), and "certainty" set from SIDE_CERTAINTY,
        which replaces any earlier value.
    """
    outlines = atolls.loc[atolls.part == "outline", ["atoll", "geometry"]]
    # By position, since the index (uid) can have repeats
    positions = gpd.GeoDataFrame(geometry=points.geometry.reset_index(drop=True))
    near = positions.sjoin_nearest(
        outlines.to_crs(points.crs), max_distance=NEAR_ATOLL_M
    )
    # Points equally near two atolls go with one
    near = near.loc[~near.index.duplicated()]

    sides = np.full(len(points), None, dtype=object)
    for atoll, group in near.groupby("atoll"):
        parts = atolls.loc[atolls.atoll == atoll].set_index("part").geometry
        water_index = load_water_index(parts)
        if water_index is None:
            warnings.warn(f"No water index for {atoll}; its points are not labelled")
            continue
        sides[group.index] = label_atoll(group.geometry, parts, water_index)

    points = cast(gpd.GeoDataFrame, points.assign(side=sides))
    return set_certainty(points, points.side.map(SIDE_CERTAINTY))


def flag_lagoon_shorelines(
    shorelines: gpd.GeoDataFrame, points: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Give shorelines the side of their nearest labelled point.

    Lines are split where the side of the nearest point changes, e.g. where a
    shoreline turns from the ocean into a channel between islets.

    Args:
        shorelines: Annual shorelines, with a named index (e.g. "year"),
            which is kept.
        points: Rates of change points from :func:`flag_lagoon_side`, in the
            same CRS.

    Returns:
        The shorelines with a "side" column (empty further than
        SHORELINE_ZONE_M from every labelled point), and "certainty" set from
        SIDE_CERTAINTY.
    """
    labelled = points.loc[points.side.notna()]
    if labelled.empty:
        return shorelines
    # e.g. shorelines read back by a --skip-merge rerun
    shorelines = cast(
        gpd.GeoDataFrame, shorelines.drop(columns="side", errors="ignore")
    )
    # Number the lines, so their pieces in separate zones can be joined again
    numbered = cast(
        gpd.GeoDataFrame, shorelines.assign(line_number=np.arange(len(shorelines)))
    )
    pieces = join_regions(numbered, _side_zones(labelled), "side")
    flagged = cast(
        gpd.GeoDataFrame,
        _join_pieces(pieces, ["line_number", "side"]).drop(columns="line_number"),
    )
    return set_certainty(flagged, flagged.side.map(SIDE_CERTAINTY))


def load_atolls(mcrmp_dir: Path) -> gpd.GeoDataFrame:
    """Load the outline, lagoon, forereef and islets of every MCRMP atoll.

    Args:
        mcrmp_dir: The folder :func:`download_mcrmp` unpacked MCRMP into,
            with one folder per country and one shapefile per atoll.

    Returns:
        One row per part of each atoll, with columns "atoll" (as
        "<country folder>/<file name>"), "part" and geometry, in OUTPUT_CRS.
    """
    paths = sorted(mcrmp_dir.glob("*/*.shp"))
    if not paths:
        raise FileNotFoundError(
            f"No MCRMP atolls in {mcrmp_dir}. Download them with download_mcrmp."
        )
    return gpd.GeoDataFrame(pd.concat(map(_load_atoll, paths), ignore_index=True))


def download_mcrmp(
    output_dir: Path, countries: Sequence[str] = (), dataset_version: str = "1.1"
) -> None:
    """Download and unpack the MCRMP atoll maps of Pacific countries.

    MCRMP "Atolls of the World" (Andréfouët et al. 2023) is on IRD's
    DataSuds, a Dataverse server, under CC BY-NC-SA 4.0. Pacific countries
    are in two of its datasets: "Atolls of Pacific Ocean"
    (https://doi.org/10.23708/OS20O0) and "Atolls of France"
    (https://doi.org/10.23708/LHTEVZ), which has New Caledonia, French
    Polynesia and Wallis and Futuna. Each country (or island group) is one zip
    of shapefiles, one per atoll, unpacked to a folder named after the zip,
    e.g. "Marshall Islands-29". Countries already on disk are skipped.

    Args:
        output_dir: The folder to unpack each country's zip into.
        countries: Country names as in the zip names, without the atoll
            count (e.g. "Kiribati" for "Kiribati-24.zip"). All if empty.
        dataset_version: The version of both datasets, so results don't
            change if they are updated.

    Raises:
        ValueError: If a country isn't in either dataset.
    """
    files = _list_country_zips(dataset_version)
    unknown = set(countries) - set(files)
    if unknown:
        raise ValueError(
            f"Unknown countries {sorted(unknown)}; choose from {sorted(files)}"
        )
    for country, (file_id, zip_name) in files.items():
        country_dir = output_dir / Path(zip_name).stem
        if (countries and country not in countries) or country_dir.exists():
            continue
        with urlopen(f"{MCRMP_SERVER}/api/access/datafile/{file_id}") as response:
            zipfile.ZipFile(BytesIO(response.read())).extractall(country_dir)


def load_water_index(parts: gpd.GeoSeries) -> xr.Dataset | None:
    """Load the coastlines water index around an atoll, from every tile
    covering it, as one raster.

    Args:
        parts: The atoll's geometries, indexed by part (see :func:`load_atolls`).

    Returns:
        One variable per tile, the median over that tile's years (see
        :func:`_median_water_index`), at PIXEL_M, in the UTM zone the grid
        gives most of the atoll's tiles. None if no tile covering the atoll
        has coastlines.
    """
    grid = buffered_grid()
    assert grid.crs is not None
    tiles = grid.loc[grid.intersects(parts.to_crs(grid.crs).loc["outline"])]
    items = [item for tile in tiles.index if (item := _tile_item(tile)) is not None]
    # e.g. an atoll outside the grid
    if not items:
        return None
    crs = f"EPSG:{tiles.epsg.mode().iloc[0]}"
    outline = parts.to_crs(crs).loc["outline"]
    area = Geometry(outline.buffer(OCEAN_MARGIN_M), crs=crs)
    return _median_water_index(items, area, crs)


def _tile_item(tile: tuple) -> Item | None:
    """The STAC Item of a tile's coastlines, or None if the tile has none.

    Args:
        tile: The tile's (column, row).
    """
    itempath = coastlineItemPath(VECTOR_DATASET_ID, VECTOR_VERSION, VECTOR_DATETIME)
    try:
        return Item.from_file(f"{HTTPS_PREFIX}/{itempath.stac_path(tile)}")
    # pystac wraps the HTTP error of a missing file in a plain Exception.
    # Anything else (e.g. a timeout) is raised, so no atoll is skipped
    # by accident.
    except Exception as error:
        if not isinstance(error.__cause__, HTTPError):
            raise
        return None


def _median_water_index(items: list[Item], area: Geometry, crs: str) -> xr.Dataset:
    """The median water index over the years of each tile, on one grid.

    Tiles have a band for each year with data, so they can have different
    numbers of bands. odc.stac reads every tile's bands by number, from the
    first tile's list, so each tile is loaded on its own.

    Returns:
        One variable per tile, named by its item id, NaN outside the tile.
    """
    geobox = GeoBox.from_geopolygon(area, resolution=PIXEL_M, crs=crs)
    # The bucket is public. Otherwise rasterio looks up AWS credentials for
    # each band it reads, which took most of the time (about 16 s a tile).
    # This applies to every odc.stac load in the process.
    odc.stac.configure_rio(cloud_defaults=True, aws={"aws_unsigned": True})
    medians = {}
    for item in items:
        years = odc.stac.load([item], geobox=geobox).squeeze("time")
        medians[item.id] = years.to_dataarray().median("variable")
    return xr.Dataset(medians)


def label_atoll(
    points: gpd.GeoSeries, parts: gpd.GeoSeries, water_index: xr.Dataset
) -> np.ndarray:
    """Which water each point near one atoll faces.

    Args:
        points: The points near the atoll.
        parts: The atoll's geometries, indexed by part (see :func:`load_atolls`).
        water_index: The water index around the atoll, as from
            :func:`load_water_index`, one variable per tile (or per year). It
            must reach OCEAN_MARGIN_M
            past the atoll's outline.

    Returns:
        "lagoon", "ocean" or "ambiguous" for each point.
    """
    geobox = cast(GeoBox, water_index.odc.geobox)
    assert geobox.crs is not None
    atoll = dict(zip(parts.index, parts.to_crs(geobox.crs)))
    points = points.to_crs(geobox.crs)
    water, lagoon, ocean, gaps = _masks(water_index, atoll, geobox)

    starts = _nearest_water(points, water, geobox.affine)
    lagoon_paths, ocean_paths = (
        _walk_paths(water, _shrink(end), starts, crosses_other=other, through_gap=gaps)
        for end, other in [(lagoon, ocean), (ocean, lagoon)]
    )
    starts_in_gap = gaps[starts[:, 0], starts[:, 1]]
    sides = _choose_side(lagoon_paths, ocean_paths, starts_in_gap)
    return _fill_ambiguous(points, sides)


def _list_country_zips(dataset_version: str) -> dict[str, tuple[int, str]]:
    """The file id and zip name of each country in both MCRMP datasets, by
    country name."""
    # Atolls of Pacific Ocean, and Atolls of France
    dataset_dois = ["doi:10.23708/OS20O0", "doi:10.23708/LHTEVZ"]
    zips = {}
    for doi in dataset_dois:
        url = (
            f"{MCRMP_SERVER}/api/datasets/:persistentId/versions/{dataset_version}"
            f"?persistentId={doi}"
        )
        with urlopen(url) as response:
            files = json.load(response)["data"]["files"]
        for file in files:
            name = file["dataFile"]["filename"]
            if name.endswith(".zip"):
                # e.g. "Marshall Islands-29.zip" is Marshall Islands, with 29 atolls
                country = name.removesuffix(".zip").rsplit("-", 1)[0]
                zips[country] = (file["dataFile"]["id"], name)
    return zips


def _masks(
    water_index: xr.Dataset, atoll: dict, geobox: GeoBox
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The water, lagoon, ocean and gaps between islets, on the water index's
    pixels.

    The ocean is outside the atoll's outline plus its forereef.
    """

    def burn(part: str) -> np.ndarray:
        if atoll[part].is_empty:
            return np.zeros(geobox.shape, dtype=bool)
        burned = rasterize([atoll[part]], geobox.shape, transform=geobox.affine)
        return np.asarray(burned == 1)

    # Land is where the median over all years is land, like the consensus
    # land in Cleaner. Where tiles overlap, their medians are combined.
    # Pixels with no data are open water.
    median = water_index.to_dataarray().median("variable")
    water = ~(median < 0).to_numpy()
    lagoon = water & burn("lagoon")
    ocean = water & (~burn("outline") | burn("forereef"))
    gaps = water & _rim_gaps(burn("islets"))
    return water, lagoon, ocean, gaps


def _load_atoll(path: Path) -> gpd.GeoDataFrame:
    """The parts of the atoll in one MCRMP shapefile, one row each."""
    polygons = gpd.read_file(path).to_crs(OUTPUT_CRS)
    polygons["geometry"] = polygons.make_valid()
    level_3, level_4 = polygons.L3_ATTRIB_, polygons.L4_ATTRIB_
    # Lines left by make_valid have no exterior ring, so union_all skips them
    reefs = shapely.get_exterior_ring(shapely.get_parts(polygons.union_all()))
    parts = dict(
        # Each reef with its holes filled; some files hold several reefs
        outline=shapely.union_all(shapely.polygons(reefs)),
        # Basins enclosed by the rim (e.g. south Mili) are lagoon too
        lagoon=polygons.loc[
            (level_3 == "Atoll lagoon") | (level_4 == "enclosed lagoon or basin")
        ].union_all(),
        # The outer reef slope, so the ocean starts about as near shore as the lagoon
        forereef=polygons.loc[level_4 == "forereef"].union_all(),
        islets=polygons.loc[level_3 == "Atoll rim land"].union_all(),
    )
    return gpd.GeoDataFrame(
        dict(atoll=f"{path.parent.name}/{path.stem}", part=list(parts)),
        geometry=list(parts.values()),
        crs=OUTPUT_CRS,
    )


def _side_zones(points: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The area nearest each point, up to SHORELINE_ZONE_M away, merged by side
    into one polygon per separate area."""
    # Points in the same place would share a cell
    points = points.loc[~points.geometry.duplicated()]
    locations = points.geometry.to_numpy()
    cells = shapely.get_parts(
        shapely.voronoi_polygons(shapely.MultiPoint(locations), ordered=True)
    )
    zones = gpd.GeoDataFrame(
        dict(side=points.side.to_numpy()),
        geometry=shapely.intersection(
            cells, shapely.buffer(locations, SHORELINE_ZONE_M)
        ),
        crs=points.crs,
    )
    # Split into separate polygons, so the overlay with shorelines only
    # compares each line with zones near it. One shape per side spanning the
    # Pacific made it take hours.
    return zones.dissolve("side", as_index=False).explode(ignore_index=True)


def _join_pieces(pieces: gpd.GeoDataFrame, keys: list[str]) -> gpd.GeoDataFrame:
    """One multi-part line for each group of `keys` (which may be empty),
    with the other columns and the index of its first piece.

    Parts of a group that meet end to end, in the same direction, are joined
    into one part. No vertices are added or moved.
    """
    parts = cast(gpd.GeoDataFrame, pieces.reset_index()).explode(ignore_index=True)
    parts = parts.loc[~parts.geometry.is_empty].reset_index(drop=True)
    group = parts.groupby(keys, dropna=False, sort=False).ngroup().to_numpy()
    # multilinestrings needs the parts sorted by group
    order = group.argsort(kind="stable")
    collected = shapely.multilinestrings(
        parts.geometry.to_numpy()[order], indices=group[order]
    )
    lines = _join_touching(collected)
    # Groups are numbered in the order they first appear, as are these rows
    first = parts.loc[~pd.Series(group).duplicated().to_numpy()]
    joined = first.set_geometry(lines).set_index(pieces.index.names)
    return cast(gpd.GeoDataFrame, joined)


def _join_touching(lines: np.ndarray) -> np.ndarray:
    """Each multi-part line with its parts that meet end to end joined.

    Directed, so parts keep the direction they were traced in. The result
    stays multi-part, so the layer has a single geometry type.
    """
    merged = shapely.line_merge(lines, directed=True)
    parts, line_index = shapely.get_parts(merged, return_index=True)
    return cast(np.ndarray, shapely.multilinestrings(parts, indices=line_index))


def _rim_gaps(islets: np.ndarray) -> np.ndarray:
    """The gaps up to MAX_GAP_M wide between islets."""
    radius = round(MAX_GAP_M / 2 / PIXEL_M)
    return binary_closing(islets, structure=disk(radius)) & ~islets


def _nearest_water(points: gpd.GeoSeries, water: np.ndarray, transform) -> np.ndarray:
    """The (row, column) of the water pixel nearest each point."""
    rows, cols = rowcol(transform, points.x, points.y)
    # distance_transform_edt's return type depends on its arguments
    _, (water_rows, water_cols) = cast(
        tuple[np.ndarray, np.ndarray],
        distance_transform_edt(~water, return_indices=True),
    )
    return np.column_stack([water_rows[rows, cols], water_cols[rows, cols]])


def _shrink(water: np.ndarray) -> np.ndarray:
    """The water more than SHRINK_M from its edge."""
    return cast(np.ndarray, distance_transform_edt(water)) * PIXEL_M > SHRINK_M


def _walk_paths(
    water: np.ndarray, end: np.ndarray, starts: np.ndarray, **masks: np.ndarray
) -> pd.DataFrame:
    """Find each start's shortest path through water to `end`.

    Returns:
        One row per start: the path's length in metres ("path_m") and the
        total of its turns in degrees ("turn_deg"), both infinite if there is
        no path, and whether it passes through each of `masks` (a column
        named after each).
    """
    no_path = [np.inf, np.inf, *[False] * len(masks)]
    columns = ["path_m", "turn_deg", *masks]
    # e.g. an atoll with no lagoon
    if not end.any():
        return pd.DataFrame([no_path] * len(starts), columns=columns)
    sealed = _seal_corners(water)
    mcp = MCP_Geometric(np.where(sealed, 1.0, np.inf))
    cumulative, _ = mcp.find_costs(np.argwhere(end))
    rows = []
    for start in map(tuple, starts):
        if not np.isfinite(cumulative[start]):
            rows.append(no_path)
            continue
        path = np.array(mcp.traceback(start))
        path_rows, path_cols = path.T
        rows.append(
            [
                cumulative[start] * PIXEL_M,
                _total_turn(_pull_taut(path, sealed)),
                *(mask[path_rows, path_cols].any() for mask in masks.values()),
            ]
        )
    return pd.DataFrame(rows, columns=columns)


def _seal_corners(water: np.ndarray) -> np.ndarray:
    """Water, with gaps between land pixels that touch only at a corner filled.

    Otherwise a diagonal step could slip between them. Allowing only
    up/down/left/right steps would also stop this, but then paths go in L
    shapes, which look like turns.
    """
    land = ~water
    top_left, top_right = land[:-1, :-1], land[:-1, 1:]
    bottom_left, bottom_right = land[1:, :-1], land[1:, 1:]
    sealed = land.copy()
    # Land on one diagonal of a 2x2 block and water on the other: fill one
    sealed[:-1, 1:] |= top_left & bottom_right & ~top_right & ~bottom_left
    sealed[:-1, :-1] |= top_right & bottom_left & ~top_left & ~bottom_right
    return ~sealed


def _pull_taut(path: np.ndarray, water: np.ndarray) -> np.ndarray:
    """The corners of a path pulled taut like a string, so it bends only where
    land is in the way. Paths on a pixel grid otherwise bend even over open
    water.

    From each corner, the next is the furthest point along the path that can
    be seen in a straight line over water.
    """
    corners = [0]
    while corners[-1] < len(path) - 1:
        here = corners[-1]
        # Binary search for the furthest point in sight
        low, high = here + 1, len(path) - 1
        while low < high:
            middle = (low + high + 1) // 2
            if _in_sight(path[here], path[middle], water):
                low = middle
            else:
                high = middle - 1
        corners.append(low)
    return path[corners].astype(float)


def _in_sight(start: np.ndarray, end: np.ndarray, water: np.ndarray) -> bool:
    """Whether the straight line between two pixels crosses only water."""
    rows, cols = line(*start, *end)
    return bool(water[rows, cols].all())


def _total_turn(corners: np.ndarray) -> float:
    """The total of the turns at a path's corners, in degrees."""
    if len(corners) < 3:
        return 0.0
    headings = np.arctan2(*np.diff(corners, axis=0).T)
    # Wrap each change of heading into -180 to 180 degrees
    turns = (np.diff(headings) + np.pi) % (2 * np.pi) - np.pi
    return float(np.degrees(np.abs(turns).sum()))


def _choose_side(
    lagoon: pd.DataFrame, ocean: pd.DataFrame, starts_in_gap: np.ndarray
) -> np.ndarray:
    """Choose each point's side from its paths to the lagoon and the ocean.

    The rules are tried in order; see the module description. A side with no
    path never wins, since its length and turn are infinite.
    """
    crossing = lagoon.crosses_other != ocean.crosses_other
    # A point on a gap's shore doesn't cross the rim by going through the gap
    rim = (lagoon.through_gap != ocean.through_gap) & ~starts_in_gap
    # NaN where neither side has a path
    difference = ocean.turn_deg - lagoon.turn_deg
    return np.select(
        [
            # e.g. the way to the ocean goes through the lagoon
            crossing & ocean.crosses_other,
            crossing & lagoon.crosses_other,
            # e.g. the way to the ocean goes between islets
            rim & ocean.through_gap,
            rim & lagoon.through_gap,
            difference > MIN_TURN_DIFFERENCE_DEGREES,
            difference < -MIN_TURN_DIFFERENCE_DEGREES,
            lagoon.path_m < ocean.path_m,
            ocean.path_m < lagoon.path_m,
        ],
        ["lagoon", "ocean"] * 4,
        default="ambiguous",
    )


def _fill_ambiguous(points: gpd.GeoSeries, sides: np.ndarray) -> np.ndarray:
    """Give ambiguous points the side of the labelled points within FILL_M,
    if there are at least two and they all have the same side."""
    ambiguous = np.flatnonzero(sides == "ambiguous")
    which, near = points.sindex.query(
        points.iloc[ambiguous], predicate="dwithin", distance=FILL_M
    )
    near_sides = pd.Series(sides[near], index=ambiguous[which])
    labelled = near_sides.loc[near_sides != "ambiguous"]
    found = labelled.groupby(level=0).agg(["nunique", "size", "first"])
    agreed = found.loc[(found["nunique"] == 1) & (found["size"] >= 2)]
    sides = sides.copy()
    sides[agreed.index] = agreed["first"]
    return sides

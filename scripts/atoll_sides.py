"""Label atoll shorelines and rates of change points as lagoon or ocean side.

A prototype for flagging lagoon-side shorelines. Lagoon water and each atoll's
outline come from MCRMP "Atolls of the World" (IRD DataSuds). Islets come from
our own shorelines for one baseline year, so their edges lie on the shorelines
being labelled.

Steps, for each atoll:

1. Build islets from the baseline shorelines.
2. Sample points along the islet edges and cast a fan of rays outward from
   each. The edge takes the side (lagoon or ocean) that most rays reach before
   hitting land. Shorelines that don't close into islets are labelled by
   casting rays from both sides.
3. Short ambiguous runs between two samples with the same side take that side.
4. Split the area around the atoll into zones nearest each sample, merged by
   side.

Shorelines from every year are then cut where they cross from one zone to
another, and points take the side of the zone they fall in.
"""

import glob
from collections.abc import Sequence
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry.base import BaseGeometry
from typer import run

BASELINE_YEAR = 2023
AMBIGUOUS = "ambiguous"
EDGE_SPACING_M = 15
# Half the distance over which an edge's direction is measured
TANGENT_HALF_LENGTH_M = 5
# Land is shrunk so rays don't hit the edge they start from
LAND_SHRINK_M = 5
RAY_LENGTH_M = 5000
RAY_ANGLES = np.radians(np.arange(-45, 46, 15))
MAX_FILL_RUN = 2


def main(
    mcrmp_dir: Path = Path("data/mcrmp/Marshall Islands-29"),
    coastlines_gpkg: Path = Path(
        "../coastlines-stats/data/dep_ls_coastlines_0-7-0-55.gpkg"
    ),
    output_gpkg: Path = Path("data/mcrmp_rmi_sides_check.gpkg"),
) -> None:
    """Label the shorelines and points of every atoll in an MCRMP country folder.

    Args:
        mcrmp_dir: Folder of MCRMP shapefiles, one per atoll.
        coastlines_gpkg: Continental coastlines GeoPackage, with the
            "shorelines_annual" and "rates_of_change" layers.
        output_gpkg: GeoPackage to write the edges, zones, shorelines and
            points to. Existing layers of the same names are replaced.
    """
    atolls = {
        Path(path).stem: load_mcrmp(Path(path))
        for path in sorted(glob.glob(f"{mcrmp_dir}/*.shp"))
    }
    edges = []
    for atoll, (outline, lagoon) in atolls.items():
        # Outlines of neighbouring atolls can touch; keep each atoll to its own
        others = shapely.union_all(
            [other for name, (other, _) in atolls.items() if name != atoll]
        )
        edges.append(label_atoll(atoll, outline, lagoon, others, coastlines_gpkg))
    edges = gpd.GeoDataFrame(pd.concat(edges, ignore_index=True))
    # All atolls at once, so neighbouring atolls' zones can't overlap
    region = shapely.union_all([outline.buffer(1000) for outline, _ in atolls.values()])
    zones = side_zones(edges, region)

    shorelines = split_shorelines(coastlines_gpkg, zones)
    points = label_points(coastlines_gpkg, zones)
    print_summary(shorelines, points)

    edges.to_file(output_gpkg, layer="side_edges")
    zones.to_file(output_gpkg, layer="side_zones")
    shorelines.to_file(output_gpkg, layer="shorelines_side")
    points.to_file(output_gpkg, layer="points_side")


def label_atoll(
    atoll: str,
    outline: shapely.Polygon,
    lagoon: BaseGeometry,
    other_atolls: BaseGeometry,
    coastlines_gpkg: Path,
) -> gpd.GeoDataFrame:
    """Label the baseline shoreline edges of one atoll.

    Args:
        atoll: Name of the atoll.
        outline: The atoll's outer edge, from :func:`load_mcrmp`.
        lagoon: The atoll's lagoon water, from :func:`load_mcrmp`.
        other_atolls: Outlines of all other atolls, which are cut out of this
            atoll's shorelines.
        coastlines_gpkg: As for :func:`main`.

    Returns:
        The labelled edge samples, with "side" and "atoll" columns. Empty if
        the atoll has no baseline shorelines.
    """
    shoreline_area = outline.buffer(100).difference(other_atolls)
    shorelines = gpd.read_file(
        coastlines_gpkg,
        layer="shorelines_annual",
        bbox=shoreline_area.bounds,
        where=f"year = {BASELINE_YEAR}",
    ).clip(shoreline_area, keep_geom_type=True)
    if shorelines.empty:
        return gpd.GeoDataFrame()
    crs = shorelines.crs
    islets = build_islets(shorelines.geometry.values)

    # Edges of closed islets: rays go outward only
    rings = islet_rings(islets)
    edges = sample_lines(rings, crs)
    outer = edges.ring_kind == "outer"
    shrunk_land = islets.buffer(-LAND_SHRINK_M)
    edges.loc[outer, "side"] = facing_side(
        edges.loc[outer], lagoon, outline, shrunk_land
    )
    edges.loc[~outer, "side"] = "pond"

    # Shorelines that don't close: rays go both ways and shorelines block them
    all_lines = shapely.union_all(shorelines.geometry.values)
    open_edges = sample_lines(open_lines(all_lines, islets), crs, first_ring=len(rings))
    if not open_edges.empty:
        open_edges["side"] = two_sided_side(open_edges, lagoon, outline, all_lines)
        edges = pd.concat([edges, open_edges], ignore_index=True)

    # Each group is named (ring, ring_kind)
    edges["side"] = edges.groupby(["ring", "ring_kind"]).side.transform(
        lambda sides: fill_short_runs(sides.to_numpy(), closed=sides.name[1] != "open")
    )
    edges["atoll"] = atoll
    return edges


def load_mcrmp(mcrmp_file: Path) -> tuple[shapely.Polygon, BaseGeometry]:
    """The atoll's outer edge and its lagoon water, in the output projection.

    Holes in the lagoon (pinnacles, patch reefs) are filled, which makes the
    ray tests much faster.
    """
    polygons = gpd.read_file(mcrmp_file).to_crs(3832)
    polygons["geometry"] = polygons.make_valid()
    whole_atoll = largest_part(polygons.union_all())
    outline = shapely.Polygon(whole_atoll.exterior)
    lagoon = polygons.loc[polygons.L3_ATTRIB_ == "Atoll lagoon"].union_all()
    lagoon = shapely.union_all(
        [shapely.Polygon(part.exterior) for part in shapely.get_parts(lagoon)]
    )
    return outline, lagoon


def largest_part(geometry: BaseGeometry) -> shapely.Polygon:
    return max(shapely.get_parts(geometry), key=lambda part: part.area)


def build_islets(lines: Sequence[BaseGeometry]) -> BaseGeometry:
    """Land polygons enclosed by the shorelines.

    Shorelines enclose both islets and the ponds within them. A face inside an
    even number of other faces is land; an odd number is a pond.
    """
    noded = shapely.get_parts(shapely.union_all(lines))
    faces = shapely.get_parts(shapely.polygonize(noded))
    filled = shapely.polygons(shapely.get_exterior_ring(faces))
    face_index, enclosing_index = shapely.STRtree(filled).query(
        shapely.point_on_surface(faces), predicate="within"
    )
    is_other = face_index != enclosing_index
    depth = np.bincount(face_index[is_other], minlength=len(faces))
    return shapely.union_all(faces[depth % 2 == 0])


def islet_rings(islets: BaseGeometry) -> list[tuple[shapely.LinearRing, str]]:
    """Each islet's outer edge and its pond edges, oriented so outward is right.

    Exteriors run counter-clockwise and holes clockwise, so the right of the
    direction of travel always faces away from land.
    """
    rings = []
    for islet in shapely.get_parts(islets):
        oriented = shapely.geometry.polygon.orient(islet, 1.0)
        rings.append((oriented.exterior, "outer"))
        rings.extend((pond, "pond") for pond in oriented.interiors)
    return rings


def open_lines(
    all_lines: BaseGeometry, islets: BaseGeometry
) -> list[tuple[shapely.LineString, str]]:
    """Shoreline parts that aren't on an islet edge."""
    islet_edges = islets.boundary.buffer(1)
    parts = shapely.get_parts(shapely.line_merge(all_lines))
    return [(part, "open") for part in parts if not part.within(islet_edges)]


def sample_lines(
    lines: Sequence[tuple[shapely.LineString, str]], crs, first_ring: int = 0
) -> gpd.GeoDataFrame:
    """Evenly spaced points on each line, with the unit normal to its right.

    Args:
        lines: Lines with their kind ("outer", "pond" or "open").
        crs: Coordinate reference system of the lines.
        first_ring: Id of the first line, so ids stay unique across calls.

    Returns:
        One row per point, with "normal_x", "normal_y", "ring" (the line's id)
        and "ring_kind".
    """
    half = TANGENT_HALF_LENGTH_M
    rows = []
    for ring_id, (line, kind) in enumerate(lines, start=first_ring):
        distances = np.arange(0, line.length, EDGE_SPACING_M)
        before = shapely.line_interpolate_point(line, np.maximum(distances - half, 0))
        after = shapely.line_interpolate_point(
            line, np.minimum(distances + half, line.length)
        )
        tangent = shapely.get_coordinates(after) - shapely.get_coordinates(before)
        tangent /= np.maximum(np.hypot(*tangent.T), 1e-9)[:, None]
        rows.append(
            pd.DataFrame(
                {
                    "geometry": shapely.line_interpolate_point(line, distances),
                    # The tangent turned clockwise by 90 degrees
                    "normal_x": tangent[:, 1],
                    "normal_y": -tangent[:, 0],
                    "ring": ring_id,
                    "ring_kind": kind,
                }
            )
        )
    columns = ["geometry", "normal_x", "normal_y", "ring", "ring_kind"]
    samples = (
        pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)
    )
    return gpd.GeoDataFrame(samples, geometry="geometry", crs=crs)


def facing_side(
    edges: gpd.GeoDataFrame,
    lagoon: BaseGeometry,
    outline: shapely.Polygon,
    land: BaseGeometry,
) -> np.ndarray:
    """The side most outward rays from each edge sample reach first."""
    return majority_side(*ray_votes(edges, lagoon, outline, land))


def two_sided_side(
    edges: gpd.GeoDataFrame,
    lagoon: BaseGeometry,
    outline: shapely.Polygon,
    all_lines: BaseGeometry,
) -> np.ndarray:
    """The side of open lines, found by casting rays both ways.

    Rays stop at the first shoreline they meet. The water side of a shoreline
    reaches lagoon or ocean, and its land side is blocked. If only one way
    reaches water, its majority decides; if both do, the sample is ambiguous.

    In a tangle of shorelines neither way reaches water. There, rays run on to
    the water instead, counting the shorelines they cross: an even count means
    that way is water, an odd count that it is land.
    """
    flipped = edges.assign(normal_x=-edges.normal_x, normal_y=-edges.normal_y)
    right = ray_votes(edges, lagoon, outline, all_lines)
    left = ray_votes(flipped, lagoon, outline, all_lines)
    side = one_way_side(right, left, sum(right) > 0, sum(left) > 0)

    tangled = (sum(right) == 0) & (sum(left) == 0)
    if tangled.any():
        tree = shapely.STRtree(shapely.get_parts(all_lines))
        right, right_land = crossing_votes(edges.loc[tangled], lagoon, outline, tree)
        left, left_land = crossing_votes(flipped.loc[tangled], lagoon, outline, tree)
        side[tangled] = one_way_side(
            right, left, sum(right) > right_land, sum(left) > left_land
        )
    return side


def one_way_side(
    right: tuple[np.ndarray, np.ndarray],
    left: tuple[np.ndarray, np.ndarray],
    right_is_water: np.ndarray,
    left_is_water: np.ndarray,
) -> np.ndarray:
    """The majority side (from lagoon and ocean votes) of the one way that is
    water. Ambiguous where both ways or neither are."""
    side = np.full(len(right_is_water), AMBIGUOUS, dtype=object)
    only_right = right_is_water & ~left_is_water
    only_left = left_is_water & ~right_is_water
    side[only_right] = majority_side(*right)[only_right]
    side[only_left] = majority_side(*left)[only_left]
    return side


def crossing_votes(
    edges: gpd.GeoDataFrame,
    lagoon: BaseGeometry,
    outline: shapely.Polygon,
    shorelines: shapely.STRtree,
) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray]:
    """Count the rays from each sample that reach water across an even number
    of shorelines.

    Returns:
        The number of rays reaching the lagoon and the ocean with an even
        count, and the number reaching either with an odd count.
    """
    lagoon_votes, ocean_votes, land_votes = (np.zeros(len(edges), int) for _ in "abc")
    # Start just off the line so the ray doesn't cross the line it's on
    for origins, rays in fan_of_rays(edges, offset_m=1):
        distances = first_hit_distances(origins, rays, [lagoon, outline.exterior])
        reached = np.isfinite(distances.min(axis=1))
        nearest = distances.argmin(axis=1)
        to_water = shorten(rays, np.where(reached, distances.min(axis=1), 0))
        even = reached & (count_crossings(to_water, shorelines) % 2 == 0)
        lagoon_votes += even & (nearest == 0)
        ocean_votes += even & (nearest == 1)
        land_votes += reached & ~even
    return (lagoon_votes, ocean_votes), land_votes


def shorten(rays: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Two-point rays cut to the given lengths from their start."""
    ends = shapely.get_coordinates(rays).reshape(-1, 2, 2)
    starts = ends[:, 0]
    directions = ends[:, 1] - starts
    directions /= np.hypot(*directions.T)[:, None]
    return shapely.linestrings(
        np.stack([starts, starts + directions * lengths[:, None]], axis=1)
    )


def count_crossings(paths: np.ndarray, shorelines: shapely.STRtree) -> np.ndarray:
    """Number of times each path crosses a shoreline."""
    path_index, line_index = shorelines.query(paths, predicate="intersects")
    crossings = shapely.intersection(
        paths[path_index], shorelines.geometries[line_index]
    )
    return np.bincount(
        path_index,
        weights=shapely.get_num_geometries(crossings),
        minlength=len(paths),
    ).astype(int)


def majority_side(lagoon_votes: np.ndarray, ocean_votes: np.ndarray) -> np.ndarray:
    side = np.full(len(lagoon_votes), AMBIGUOUS, dtype=object)
    side[lagoon_votes > ocean_votes] = "lagoon"
    side[ocean_votes > lagoon_votes] = "ocean"
    return side


def ray_votes(
    edges: gpd.GeoDataFrame,
    lagoon: BaseGeometry,
    outline: shapely.Polygon,
    land: BaseGeometry,
) -> tuple[np.ndarray, np.ndarray]:
    """Count the rays from each sample that reach lagoon or ocean before land.

    Returns:
        The number of rays reaching the lagoon first, and the ocean first.
    """
    lagoon_votes = np.zeros(len(edges), int)
    ocean_votes = np.zeros(len(edges), int)
    # Start just past the shrunken land so the ray misses its own edge
    for origins, rays in fan_of_rays(edges, offset_m=LAND_SHRINK_M + 1):
        distances = first_hit_distances(origins, rays, [lagoon, outline.exterior, land])
        first = distances.argmin(axis=1)
        reached = np.isfinite(distances.min(axis=1))
        lagoon_votes += reached & (first == 0)
        ocean_votes += reached & (first == 1)
    return lagoon_votes, ocean_votes


def fan_of_rays(edges: gpd.GeoDataFrame, offset_m: float):
    """For each ray angle, the ray origins (as points) and the rays.

    Rays fan out around each sample's normal, starting offset_m along it.
    A ray reaches the ocean when it crosses the atoll's outline.
    """
    starts = shapely.get_coordinates(edges.geometry.values)
    normals = edges[["normal_x", "normal_y"]].to_numpy()
    for angle in RAY_ANGLES:
        rotation = np.array(
            [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
        )
        directions = normals @ rotation
        origins = starts + directions * offset_m
        ends = starts + directions * RAY_LENGTH_M
        yield shapely.points(origins), shapely.linestrings(
            np.stack([origins, ends], axis=1)
        )


def first_hit_distances(
    origins: np.ndarray, rays: np.ndarray, targets: list[BaseGeometry]
) -> np.ndarray:
    """Distance from each origin to where its ray first meets each target.

    Returns:
        One row per ray and one column per target; infinite where missed.
    """
    hits = [shapely.intersection(rays, target) for target in targets]
    return np.column_stack(
        [
            np.where(shapely.is_empty(hit), np.inf, shapely.distance(origins, hit))
            for hit in hits
        ]
    )


def fill_short_runs(sides: np.ndarray, closed: bool) -> np.ndarray:
    """Give short ambiguous runs the side of their neighbours, if both agree.

    Args:
        sides: Sides of consecutive samples along one line.
        closed: Whether the line is a ring, so its last sample is next to its
            first. Runs at the ends of an open line are left alone.
    """
    # Start a ring at a labelled sample, so no run wraps past the end
    shift = int(np.argmax(sides != AMBIGUOUS)) if closed else 0
    sides = np.roll(sides, -shift)
    for start, end in ambiguous_runs(sides):
        before = sides[start - 1] if start > 0 else None
        after = sides[end % len(sides)] if closed or end < len(sides) else None
        if end - start <= MAX_FILL_RUN and before is not None and before == after:
            sides[start:end] = before
    return np.roll(sides, shift)


def ambiguous_runs(sides: np.ndarray) -> list[tuple[int, int]]:
    """Start and end (exclusive) of each run of ambiguous samples."""
    padded = np.concatenate([[False], sides == AMBIGUOUS, [False]])
    changes = np.flatnonzero(np.diff(padded.astype(int)))
    return list(zip(changes[::2], changes[1::2]))


def side_zones(edges: gpd.GeoDataFrame, region: BaseGeometry) -> gpd.GeoDataFrame:
    """Split a region by nearest edge sample, merged by atoll and side.

    On a narrow islet the lagoon and ocean zones meet halfway across it.
    """
    # Samples at the same place would share a zone
    edges = edges.loc[~edges.geometry.duplicated()]
    cells = shapely.voronoi_polygons(
        shapely.MultiPoint(edges.geometry.values), extend_to=region, ordered=True
    )
    zones = gpd.GeoDataFrame(
        {"atoll": edges.atoll.values, "side": edges.side.values},
        geometry=shapely.intersection(shapely.get_parts(cells), region),
        crs=edges.crs,
    )
    return zones.dissolve(["atoll", "side"], as_index=False)


def split_shorelines(
    coastlines_gpkg: Path, zones: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Every year's shorelines, cut at zone edges, each piece with its zone's side."""
    shorelines = gpd.read_file(
        coastlines_gpkg, layer="shorelines_annual", bbox=tuple(zones.total_bounds)
    )
    pieces = shorelines.overlay(zones, how="intersection", keep_geom_type=True)
    return pieces.explode(ignore_index=True)


def label_points(coastlines_gpkg: Path, zones: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Rates of change points in the zones, with their zone's side."""
    points = gpd.read_file(
        coastlines_gpkg,
        layer="rates_of_change",
        bbox=tuple(zones.total_bounds),
        columns=["uid", "rate_time", "sig_time", "certainty"],
    )
    return points.sjoin(zones, predicate="within").drop(columns="index_right")


def print_summary(shorelines: gpd.GeoDataFrame, points: gpd.GeoDataFrame) -> None:
    lengths_km = shorelines.length.groupby(shorelines.side).sum() / 1000
    print("Shoreline length by side (km):", lengths_km.round().to_string(), sep="\n")
    short = shorelines.length < 30
    print(f"Pieces: {len(shorelines)}, of which shorter than 30 m: {short.sum()}")
    print("Points by side:", points.side.value_counts().to_string(), sep="\n")
    by_atoll = points.groupby("atoll").side.value_counts(normalize=True)
    print(by_atoll.unstack(fill_value=0).round(2).to_string())


if __name__ == "__main__":
    run(main)

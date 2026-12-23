"""A :class:`Writer` object definition to write coastline raster & vector output data."""

from collections.abc import Callable
from typing import cast

from coastlines.vector import vector_schema
from dep_tools.aws import write_to_s3
from dep_tools.namers import S3ItemPath
from dep_tools.stac_utils import get_stac_item, set_stac_properties
from dep_tools.writers import Writer
from geopandas import GeoDataFrame
from pystac import Asset, Item
from xarray import Dataset

WATER_INDEX_ASSET = "water_index"
"""The asset name of the water index raster, also used in its file name."""

COASTLINES_EXT = ".gpkg"
RATES_OF_CHANGE_EXT = "_roc.gpkg"


class CoastlineWriter(Writer):
    def __init__(
        self,
        itempath: S3ItemPath,
        source_items: Callable[[], list[dict]] | None = None,
        **kwargs,
    ):
        """Initialize the writer.

        Args:
            itempath: Names the output files.
            source_items: Called when writing, to get the Landsat scenes the
                outputs were made from (e.g. the `landsat_items` of a
                :class:`MultiyearMosaicLoader`). They are written to S3
                directly, not through `kwargs`.
            **kwargs: Passed to :func:`write_to_s3` for every other output
                (e.g. `overwrite`).
        """
        self._itempath = itempath
        self._source_items = source_items
        self._kwargs = kwargs

    def write(
        self,
        data: tuple[Dataset, GeoDataFrame, GeoDataFrame | None],
        item_id: str,
    ) -> list[str]:
        """Write the water index raster, coastlines, rates of change and a
        STAC Item describing them.

        The STAC Item is written last, so it only exists if the other
        outputs were written.

        Args:
            data: The water index, coastlines and (optional) rates of change
                points, as returned by :class:`Cleaner`.
            item_id: The id of the tile.

        Returns:
            The paths of the written files.
        """
        water_index, contours, rates_of_change = data
        # float32 is half the size of float64, and ample precision for an
        # index. The version is saved in the raster's tags, as for the mosaics.
        water_index = water_index.astype("float32").assign_attrs(
            dep_version=self._itempath.version
        )
        raster_path = self._path(item_id, ".tif", WATER_INDEX_ASSET)
        # The odc writer would drop the band names (the years)
        raster_metadata = self._write(water_index, raster_path, use_odc_writer=False)
        paths = [
            raster_path,
            self._write_vector(
                contours,
                item_id,
                COASTLINES_EXT,
                layer_prefix="lines",
                geometry=["MultiLineString", "LineString"],
            ),
        ]
        if rates_of_change is not None:
            paths.append(
                self._write_vector(
                    rates_of_change,
                    item_id,
                    RATES_OF_CHANGE_EXT,
                    layer_prefix="roc",
                    geometry="Point",
                    # This is too short in the deafrica schema
                    schema_overrides=dict(outl_time="str:130"),
                )
            )
        item = coastlines_stac_item(
            self._itempath,
            item_id,
            raster_metadata,
            rates_of_change is not None,
            source_items=self._source_items() if self._source_items else None,
        )
        stac_path = self._path(item_id, ".stac-item.json")
        self._write(item, stac_path)
        paths.append(stac_path)
        return paths

    def _write_vector(
        self,
        data: GeoDataFrame,
        item_id: str,
        ext: str,
        layer_prefix: str,
        geometry: str | list[str],
        schema_overrides: dict[str, str] | None = None,
    ) -> str:
        path = self._path(item_id, ext)
        # e.g. lines_075_025 for tile (75, 25), as in the file names
        tile_id = self._itempath._format_item_id(item_id, join_str="_")
        self._write(
            data,
            path,
            driver="GPKG",
            engine="fiona",
            layer=f"{layer_prefix}_{tile_id}",
            schema=_schema(data, geometry, schema_overrides or {}),
        )
        return path

    def _path(self, item_id: str, ext: str, asset_name: str | None = None) -> str:
        return self._itempath.path(item_id, asset_name, ext=ext)

    def _write(
        self, data: Dataset | GeoDataFrame | Item, path: str, **kwargs
    ) -> dict | None:
        """Write `data` to `path` in the bucket.

        Returns:
            For rasters, the file and band information found while writing,
            as returned by :func:`write_to_s3`. Otherwise None.
        """
        return write_to_s3(
            data, path=path, bucket=self._itempath.bucket, **self._kwargs, **kwargs
        )


def coastlines_stac_item(
    itempath: S3ItemPath,
    item_id,
    raster_metadata: dict | None,
    has_rates_of_change: bool,
    source_items: list[dict] | None = None,
) -> Item:
    """A STAC Item for the outputs of one tile, as written by
    :class:`CoastlineWriter`.

    Args:
        itempath: Names the output files. Its time is the period of the
            coastlines, e.g. "1999_2025".
        item_id: The id of the tile.
        raster_metadata: The file and band information of the water index
            raster, as returned by :func:`write_to_s3` when it was written. If
            None, the raster is read from its URL instead.
        has_rates_of_change: Whether a rates of change file was written.
        source_items: The Landsat scenes the outputs were made from. If
            given, they are written as a stac-geoparquet file next to the
            outputs, as for the mosaics.

    Returns:
        The STAC Item, with assets for the water index raster, the
        coastline and rates of change GeoPackages and (if given) the list of
        Landsat scenes.
    """
    # get_stac_item only uses the data for its asset names and dates, so one
    # empty variable stands for the multi-band raster
    data = Dataset({WATER_INDEX_ASSET: ((), 0)})
    data = set_stac_properties(data, data, period=itempath.time.replace("_", "/"))
    metadata = dict(raster_metadata or {})
    raster_bytes = metadata.pop("_bytes", None)
    bands = metadata.pop("raster:bands", None)
    item = get_stac_item(
        itempath,
        item_id,
        data,
        with_raster=True,
        raster_info={WATER_INDEX_ASSET: bands} if bands else None,
        file_info={WATER_INDEX_ASSET: metadata} if metadata else None,
        sample_cog_bytes=raster_bytes,
        # list is invariant, so a list of dicts isn't a list of Items or dicts
        source_items=cast(list[Item | dict] | None, source_items),
    )

    vector_assets: dict[str, tuple[str, str]] = dict(
        coastlines=("Annual coastlines", COASTLINES_EXT)
    )
    if has_rates_of_change:
        vector_assets["rates_of_change"] = ("Rates of change", RATES_OF_CHANGE_EXT)
    for name, (title, ext) in vector_assets.items():
        item.add_asset(
            name,
            Asset(
                href=itempath.path(item_id, ext=ext, absolute=True),
                media_type="application/geopackage+sqlite3",
                roles=["data"],
                title=title,
            ),
        )
    return item


def _schema(
    data: GeoDataFrame, geometry: str | list[str], overrides: dict[str, str]
) -> dict[str, dict[str, str] | str | list[str]]:
    """Build the output schema from the DEA Coastlines column types, with
    changes for this project."""
    properties = vector_schema(data)
    # vector_schema includes the reset index as a column, which we don't write
    properties.pop("index", None)
    properties.update(eez_territory="str:3", **overrides)
    return dict(properties=properties, geometry=geometry)

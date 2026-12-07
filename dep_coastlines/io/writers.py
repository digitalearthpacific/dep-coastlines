"""A :class:`Writer` object definition to write coastline raster & vector output data."""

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
    def __init__(self, itempath: S3ItemPath, **kwargs):
        """Initialize the writer.

        Args:
            itempath: Names the output files.
            **kwargs: Passed to :func:`write_to_s3` for every output (e.g.
                `overwrite`).
        """
        self._itempath = itempath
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
        # Half the size of float64, and ample precision for an index
        water_index = water_index.astype("float32")
        paths = [
            self._write(
                water_index,
                item_id,
                ".tif",
                asset_name=WATER_INDEX_ASSET,
                use_odc_writer=False,
            ),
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
            self._itempath, item_id, water_index, rates_of_change is not None
        )
        paths.append(self._write(item, item_id, ".stac-item.json"))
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
        schema = _schema(data, geometry, schema_overrides or {})
        return self._write(
            data,
            item_id,
            ext,
            driver="GPKG",
            engine="fiona",
            layer=f"{layer_prefix}_{item_id}",
            schema=schema,
        )

    def _write(
        self,
        data: Dataset | GeoDataFrame | Item,
        item_id: str,
        ext: str,
        asset_name: str | None = None,
        **kwargs,
    ) -> str:
        path = self._itempath.path(item_id, asset_name, ext=ext)
        write_to_s3(
            data, path=path, bucket=self._itempath.bucket, **self._kwargs, **kwargs
        )
        return path


def coastlines_stac_item(
    itempath: S3ItemPath,
    item_id,
    water_index: Dataset,
    has_rates_of_change: bool,
) -> Item:
    """A STAC Item for the outputs of one tile, as written by
    :class:`CoastlineWriter`.

    Args:
        itempath: Names the output files. Its time is the period of the
            coastlines, e.g. "1999_2025".
        item_id: The id of the tile.
        water_index: The water index, with a variable for each year. Its
            raster must already be written.
        has_rates_of_change: Whether a rates of change file was written.

    Returns:
        The STAC Item, with assets for the water index raster and the
        coastline and rates of change GeoPackages.
    """
    # get_stac_item adds an asset for each variable, so the years are
    # combined into one variable for the single multi-band raster.
    data = water_index.to_array("year").to_dataset(name=WATER_INDEX_ASSET)
    data = set_stac_properties(data, data, period=itempath.time.replace("_", "/"))
    item = get_stac_item(itempath, item_id, data, with_raster=True)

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

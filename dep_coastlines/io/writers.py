"""A :class:`Writer` object definition to write coastline raster & vector output data."""

from coastlines.vector import vector_schema
from dep_tools.aws import write_to_s3
from dep_tools.namers import S3ItemPath
from dep_tools.writers import Writer
from geopandas import GeoDataFrame
from xarray import Dataset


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
        output: tuple[Dataset, GeoDataFrame, GeoDataFrame | None],
        item_id: str,
    ) -> list[str]:
        """Write the water index raster, coastlines and rates of change.

        Args:
            output: The water index, coastlines and (optional) rates of change
                points, as returned by :class:`Cleaner`.
            item_id: The id of the tile.

        Returns:
            The paths of the written files.
        """
        water_index, contours, rates_of_change = output
        paths = [
            self._write(water_index, item_id, ".tif", use_odc_writer=False),
            self._write_vector(
                contours,
                item_id,
                ".gpkg",
                layer_prefix="lines",
                geometry=["MultiLineString", "LineString"],
            ),
        ]
        if rates_of_change is not None:
            paths.append(
                self._write_vector(
                    rates_of_change,
                    item_id,
                    "_roc.gpkg",
                    layer_prefix="roc",
                    geometry="Point",
                    # This is too short in the deafrica schema
                    schema_overrides=dict(outl_time="str:130"),
                )
            )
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
        self, data: Dataset | GeoDataFrame, item_id: str, ext: str, **kwargs
    ) -> str:
        path = self._itempath.path(item_id, ext=ext)
        write_to_s3(
            data, path=path, bucket=self._itempath.bucket, **self._kwargs, **kwargs
        )
        return path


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

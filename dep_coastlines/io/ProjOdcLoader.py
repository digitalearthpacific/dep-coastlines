import geopandas as gpd
from dep_tools.loaders import OdcLoader
from pystac import Item, ItemCollection


class ProjOdcLoader(OdcLoader):
    """An OdcLoader which allows custom projections for each load. An integer
    EPSG code must be available in the 'epsg' column of the supplied area.

    For context, see https://github.com/digitalearthpacific/dep-coastlines/issues/34
    """

    # Unlike the base class, areas are required and must be a GeoDataFrame
    def load(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, items: list[Item] | ItemCollection, areas: gpd.GeoDataFrame
    ):
        if "epsg" not in areas.columns:
            raise ValueError(
                "An `epsg` column must exist in the supplied area and represent a valid integer EPSG code."
            )
        self._kwargs["crs"] = int(areas.iloc[0].epsg)
        return super().load(items, areas)

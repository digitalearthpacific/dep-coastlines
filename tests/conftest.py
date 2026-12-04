import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import box


@pytest.fixture(scope="session")
def tile_area() -> gpd.GeoDataFrame:
    """Tile (63, 19) of the analysis grid, in Fiji. It is in the debug grid.

    The loaders only use the index of the area (the tile id), so the analysis
    grid isn't needed.
    """
    return gpd.GeoDataFrame(
        dict(epsg=[32660]),
        geometry=[box(178, -18, 179, -17)],
        index=pd.MultiIndex.from_tuples([(63, 19)], names=["column", "row"]),
        crs=4326,
    )

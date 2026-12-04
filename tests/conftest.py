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


@pytest.fixture(scope="session")
def existing_mosaic_version() -> str:
    """A mosaic version that is on S3, so tests don't depend on the current
    version having been run. The cloud model of the same version is in the
    package."""
    return "0.8.1"

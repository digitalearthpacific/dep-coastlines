import json
import sys
from itertools import product
from pathlib import Path
from typing import Annotated

import geopandas as gpd
import odc.stac
import pandas as pd
import rioxarray
import typer
from coastlines.raster import tide_cutoffs
from dask.distributed import Client as DaskClient
from dep_tools.aws import object_exists, write_to_s3
from dep_tools.parsers import bool_parser
from dep_tools.s2_utils import mask_clouds
from eo_tides import pixel_tides as eo_pixel_tides
from numpy.dtypes import DateTime64DType
from pystac_client import Client
from shapely import box

from dep_coastlines.config import TIDE_MODEL
from validation.util import make_tides

CHUNK_SIZE = 8192

OUTPUT_DIR = Path("data/validation/s2_mosaics")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

app = typer.Typer()


def load_s2(s2_tile, year):
    s2_catalog = "https://earth-search.aws.element84.com/v1"
    client = Client.open(s2_catalog)

    s2_items = client.search(
        datetime=year,
        collections=["sentinel-2-l2a"],
        query={"grid:code": {"eq": f"MGRS-{s2_tile.lstrip('0')}"}},
    ).items()
    return odc.stac.load(
        s2_items,
        bands=["red", "green", "blue", "scl"],
        chunks=dict(x=CHUNK_SIZE, y=CHUNK_SIZE),
        anchor="center",
    )


def load_ocm(s2_tile, year):
    ocm_catalog = "https://stac.staging.digitalearthpacific.io"
    ocm_client = Client.open(ocm_catalog)

    ocm_items = ocm_client.search(
        collections=["dep_s2_ocm"],
        datetime=year,
        query={"grid:code": {"eq": f"MGRS-{s2_tile.lstrip('0')}"}},
    ).items()
    return odc.stac.load(
        ocm_items, chunks=dict(x=CHUNK_SIZE, y=CHUNK_SIZE), anchor="center"
    )


def all_time_tides(ds):
    all_time = pd.date_range(start="1984", end="2025", freq="16d").tolist()
    gdf = gpd.GeoDataFrame(geometry=[box(*ds.rio.bounds())], crs=ds.rio.crs)
    return make_tides(gdf, crs=ds.rio.crs, time=all_time)


def filter_by_tides(ds):
    all_tides = eo_pixel_tides(
        ds,
        pd.date_range(start="1984", end="2025", freq="16d").tolist(),
        resample=False,
        resolution=3300,
        directory="data/raw/tidal_models",
        model=TIDE_MODEL,
    )
    # 1st argument not used
    tide_cutoff_min, tide_cutoff_max = tide_cutoffs(ds=None, tides_da=all_tides)
    tide_cutoff_min_hr = (
        tide_cutoff_min.interp(x=ds.x, y=ds.y)
        .compute()
        .chunk(x=CHUNK_SIZE, y=CHUNK_SIZE)
    )
    tide_cutoff_max_hr = (
        tide_cutoff_max.interp(x=ds.x, y=ds.y)
        .compute()
        .chunk(x=CHUNK_SIZE, y=CHUNK_SIZE)
    )
    ds_tides = eo_pixel_tides(
        ds,
        dask_chunks=(CHUNK_SIZE, CHUNK_SIZE),
        dask_compute=False,
        directory="data/raw/tidal_models",
        model=TIDE_MODEL,
    )

    tide_bool = (ds_tides >= tide_cutoff_min_hr) & (ds_tides <= tide_cutoff_max_hr)
    tide_bool["time"] = tide_bool.time.astype(DateTime64DType)
    return ds.where(tide_bool)


@app.command()
def create_mosaic(tile: str, year: str):
    bucket = "dep-public-staging"
    path = f"dep_ls_coastlines/validation/s2_mosaics/{tile}_{year}.tif"
    if not object_exists(bucket=bucket, key=path):
        s2 = load_s2(tile, year)
        ocm = load_ocm(tile, year)

        s2 = filter_by_tides(s2)

        output = (
            # mask_clouds works on Datasets, though only annotated for DataArrays
            mask_clouds(s2)  # pyright: ignore[reportArgumentType]
            .where((ocm.mask == 0) & (s2 != 0))[["red", "green", "blue"]]
            .median(dim="time")
        )

        write_to_s3(
            output,
            path=path,
            bucket=bucket,
            use_odc_writer=False,
        )


@app.command()
def tiles_and_years(
    output_json: Annotated[str, typer.Option(parser=bool_parser)] = "False",
):
    output = _tiles_and_years()
    return (
        json.dump([{"tile": tile, "year": year} for tile, year in output], sys.stdout)
        if output_json
        else output
    )


def main():
    for tile, year in _tiles_and_years():
        create_mosaic(tile, str(year))


def _tiles_and_years():
    """All combinations of the selected tiles and years."""
    selected_tiles = [
        "59NLG",
        "56MKU",
        "01KGU",
        "07LFL",
        "01KHV",
        "56MQU",
        "60KWF",
        "59NLG",
        "54LYR",
        "01KFS",
        "55MEM",
        "57LXK",
        "57NVH",
        "58KEB",
        "58KHF",
        "59NQB",
        "60KXF",
        "60LYR",
    ]
    years = range(2017, 2025)
    return product(selected_tiles, years)


if __name__ == "__main__":
    with DaskClient():
        app()

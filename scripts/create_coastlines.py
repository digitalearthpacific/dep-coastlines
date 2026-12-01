"""Perform annual coastline and rates-of-change extraction from mosaics."""

from typing import Annotated

import boto3
from dask.distributed import Client
from dep_tools.task import ErrorCategoryAreaTask
from odc.stac import configure_s3_access
from typer import Option, run

from dep_coastlines.cloud_model import SavedModel  # noqa
from dep_coastlines.common import coastlineItemPath, coastlineLogger
from dep_coastlines.config import (
    MOSAIC_VERSION,
    VECTOR_DATASET_ID,
    VECTOR_END_YEAR,
    VECTOR_START_YEAR,
    VECTOR_VERSION,
)
from dep_coastlines.grid import buffered_grid
from dep_coastlines.io import CoastlineWriter, MultiyearMosaicLoader
from dep_coastlines.vector import Cleaner


def main(
    column: Annotated[str, Option()],
    row: Annotated[str, Option()],
    version: Annotated[str, Option()],
    start_year: Annotated[int, Option()] = VECTOR_START_YEAR,
    end_year: Annotated[int, Option()] = VECTOR_END_YEAR,
    water_index: str = "twndwi",
) -> None:
    """Process a single tile of data.

    Args:
        column: The column of the DE Pacific tile.
        row: The row of the DE Pacific tile.
        version: The version of the output coastlines data.
        start_year: As for :func:`process_id`.
        end_year: As for :func:`process_id`.
        water_index: As for :func:`process_id`.
    """
    configure_s3_access(cloud_defaults=True, requester_pays=True)
    boto3.setup_default_session()
    with Client():
        process_id(
            (int(column), int(row)),
            version=version,
            start_year=start_year,
            end_year=end_year,
            water_index=water_index,
        )


def process_id(
    task_id: tuple[int, int],
    dataset_id: str = VECTOR_DATASET_ID,
    version: str = VECTOR_VERSION,
    start_year: int = VECTOR_START_YEAR,
    end_year: int = VECTOR_END_YEAR,
    water_index: str = "twndwi",
) -> None:
    """Extract annual coastlines and rates of change for a tile and save to S3.

    Args:
        task_id: The DE Pacific tile id, as (column, row).
        dataset_id: The dataset identifier for the output.
        version: The version of the output coastlines data.
        start_year: The first year of coastlines. Also the base year for
            rates-of-change statistics.
        end_year: The last year of coastlines.
        water_index: The name of the water index used to trace coastlines.
    """
    namer = coastlineItemPath(dataset_id, version, time=f"{start_year}/{end_year}")
    logger = coastlineLogger(namer, dataset_id=dataset_id)

    loader = MultiyearMosaicLoader(
        start_year=start_year,
        end_year=end_year,
        version=MOSAIC_VERSION,
    )
    processor = Cleaner(
        water_index=water_index,
        initial_year=start_year,
    )
    writer = CoastlineWriter(
        namer,
        extra_attrs=dict(dep_version=version),
    )

    # dep-tools types task ids as str, but its grids use (column, row) tuples.
    ErrorCategoryAreaTask(
        task_id,  # pyright: ignore[reportArgumentType]
        buffered_grid().loc[[task_id]],
        loader,
        processor,
        writer,
        logger,
    ).run()


if __name__ == "__main__":
    run(main)

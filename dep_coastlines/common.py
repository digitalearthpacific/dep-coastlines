"""Functions used in more than one place."""

import re
import sys
from logging import INFO, Logger, StreamHandler
from pathlib import Path

from dep_tools.namers import S3ItemPath

import dep_coastlines.config as config
from dep_coastlines.task_status import StatusHandler, status_store


def coastlineItemPath(dataset_id: str, version: str, time: str) -> S3ItemPath:
    """Get the :class:`ItemPath` used to name coastlines data.

    Args:
        dataset_id: The dataset id. Typically a subfolder definition, for
            instance "coastlines/interim/mosaic".
        version: The version.
        time: The time, e.g. "1999/2024"

    Returns: An :class:`ItemPath` ready to name output files.
    """
    namer = S3ItemPath(
        bucket=config.BUCKET,
        sensor="ls",
        dataset_id=dataset_id,
        version=version,
        time=time.replace("/", "_"),
        zero_pad_numbers=True,
        # Known in advance, so no AWS credentials are needed to look it up
        region=config.REGION,
    )
    namer.item_prefix = re.sub("_interim|_raw|_processed", "", namer.item_prefix)
    return namer


def continental_gpkg(version: str) -> Path:
    """The local continental GeoPackage of `version`, with the
    shorelines_annual and rates_of_change layers."""
    return continental_output_dir(version) / f"dep_ls_coastlines_{version}.gpkg"


def continental_s3_folder(version: str) -> str:
    """The S3 folder (bucket and prefix) of the continental outputs of `version`."""
    return f"{config.BUCKET}/dep_ls_coastlines/processed/{version}"


def continental_output_dir(version: str) -> Path:
    """The local folder for the continental outputs of `version`."""
    return Path(f"data/processed/{version}")


def coastlineLogger(itempath: S3ItemPath, dataset_id: str) -> Logger:
    """Get a logger which prints messages and records the status of each task.

    Task statuses are written next to the task outputs by
    :class:`dep_coastlines.task_status.StatusHandler`.

    Args:
        itempath: The ItemPath which names the task outputs.
        dataset_id: The dataset id.

    Returns:
        The logger.

    """
    # A new Logger rather than logging.getLogger, so repeated calls don't
    # add handlers to the same shared logger
    logger = Logger(dataset_id, level=INFO)
    logger.addHandler(StreamHandler(sys.stdout))
    logger.addHandler(StatusHandler(status_store(itempath), itempath))
    return logger

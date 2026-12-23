"""Print a list of ids which need to be processed."""

import json
import sys
from collections.abc import Callable
from functools import partial
from typing import Annotated, cast

import pandas as pd
from dep_tools.parsers import bool_parser, datetime_parser
from typer import Option, run

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.config import DATASET_DEFAULTS
from dep_coastlines.grid import buffered_grid
from dep_coastlines.task_status import read_statuses, remove_done_tasks, status_store


def print_ids(
    dataset_id: Annotated[str, Option()],
    version: Annotated[str | None, Option()] = None,
    datetime: Annotated[str | None, Option()] = None,
    skip_completed: Annotated[str, Option(parser=bool_parser)] = "True",
    retry_errors: Annotated[str, Option(parser=bool_parser)] = "True",
):
    """Print a list of tile ids and time periods to process.

    Boolean options are false only when given the exact string "False"; any
    other value is true.

    Args:
        dataset_id: The dataset id.
        version: The output data version. Defaults to the version in
            :mod:`dep_coastlines.config` for `dataset_id`.
        datetime: The time period(s) to process, parsed by
            :func:`dep_tools.parsers.datetime_parser`. One of:

            - ``<year>``: one task per tile for that year.
            - ``<year 1>_<year 2>``: one task per tile for each year in the
              inclusive range.
            - Any other string, such as ``2000/2024``: one task per tile, with
              the string passed through unchanged as a single time period.

            Defaults to the full period in :mod:`dep_coastlines.config` for
            `dataset_id`.
        skip_completed: Whether to skip tasks recorded as completed in their
            status files (see :mod:`dep_coastlines.task_status`), including
            those which had no data to process. Use "False" to run every task
            again.
        retry_errors: If `skip_completed` is true, whether to run tasks which
            failed. If false, every task with a status file is skipped.

    Returns: Nothing. A JSON list of objects of the form
        ``{"column": int, "row": int, "datetime": str}`` is written to stdout.
    """
    version, datetime = _config_defaults(dataset_id, version, datetime)
    params = _task_params(
        periods=datetime_parser(datetime),
        get_ids=partial(
            _get_ids,
            version=version,
            dataset_id=dataset_id,
            skip_completed=cast(bool, skip_completed),
            retry_errors=cast(bool, retry_errors),
        ),
    )
    json.dump(params, sys.stdout)


def _config_defaults(
    dataset_id: str, version: str | None, datetime: str | None
) -> tuple[str, str]:
    """Fill in a missing version or time period from the config.

    Args:
        dataset_id: The dataset id.
        version: The version given, if any.
        datetime: The time period given, if any.

    Returns: The version and time period.

    Raises:
        ValueError: If a value is missing and `dataset_id` has no defaults.
    """
    defaults = DATASET_DEFAULTS.get(dataset_id)
    if defaults is None and (version is None or datetime is None):
        raise ValueError(f"No default version or datetime for {dataset_id}; give both.")
    default_version, default_datetime = defaults or (None, None)
    return cast(str, version or default_version), cast(
        str, datetime or default_datetime
    )


def _task_params(
    periods: list[str],
    get_ids: Callable[[str], list[tuple[int, int]]],
) -> list[dict[str, int | str]]:
    """Build the task parameters for each time period and tile.

    Args:
        periods: The time periods to process.
        get_ids: Returns the (column, row) ids of the tiles to process for a
            single time period, e.g. :func:`_get_ids` with its other
            arguments filled in.

    Returns: A list of dictionaries with keys `column`, `row`, and `datetime`.
    """
    return [
        {"column": column, "row": row, "datetime": period}
        for period in periods
        for column, row in get_ids(period)
    ]


def _get_ids(
    datetime: str,
    version: str,
    dataset_id: str,
    skip_completed: bool = True,
    retry_errors: bool = True,
    grid: pd.DataFrame | None = None,
) -> list[tuple[int, int]]:
    """Get the ids of the tiles to process for a single time period.

    Args:
        datetime: A single time period, e.g. "2024" or "2000/2024".
        version: The output data version.
        dataset_id: The dataset id.
        skip_completed: Whether to remove tiles recorded as completed.
        retry_errors: If `skip_completed` is true, whether to keep tiles which
            failed.
        grid: The grid to select tiles from, indexed by (column, row). Defaults
            to :func:`dep_coastlines.grid.buffered_grid`.

    Returns: The (column, row) ids of the tiles to process.
    """
    tiles: pd.DataFrame = buffered_grid() if grid is None else grid
    if skip_completed:
        namer = coastlineItemPath(dataset_id=dataset_id, version=version, time=datetime)
        statuses = read_statuses(status_store(namer), namer, tiles.index.to_list())
        tiles = remove_done_tasks(tiles, statuses, retry_errors)

    return tiles.index.to_list()


if __name__ == "__main__":
    run(print_ids)

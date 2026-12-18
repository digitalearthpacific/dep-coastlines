"""Record the outcome of each processing task in a file next to its outputs.

Each task writes a ``.status.json`` file in the folder of its outputs, with
the same name as its STAC Item would have. The file follows the schema.org
`Action <https://schema.org/Action>`_ type, as used by Workflow Run RO-Crate,
for example::

    {
      "@context": "https://schema.org",
      "@type": "CreateAction",
      "name": "coastlines/interim/mosaic",
      "identifier": "063_019",
      "startTime": "2026-12-08T01:00:00+00:00",
      "endTime": "2026-12-08T01:42:00+00:00",
      "actionStatus": "https://schema.org/FailedActionStatus",
      "error": {"@type": "Thing", "name": "load error",
                "description": "TimeoutError: ..."}
    }

Tasks with nothing to process (see :data:`NO_OUTPUT_STATUSES`) are recorded
as completed with no result, so they are not retried.
"""

import asyncio
import json
from copy import copy
from datetime import datetime, timezone
from logging import Handler, LogRecord

import obstore
import pandas as pd
from dep_tools.aws import s3_store
from dep_tools.namers import S3ItemPath
from obstore.store import ObjectStore

from dep_coastlines.config import REGION

COMPLETED = "https://schema.org/CompletedActionStatus"
FAILED = "https://schema.org/FailedActionStatus"

NO_OUTPUT_STATUSES = {"no items for areas", "no output from processor"}
"""Statuses logged by :class:`dep_tools.task.ErrorCategoryAreaTask` for
tasks with nothing to process."""


class StatusHandler(Handler):
    """Write each task status message to a status file next to the task's
    outputs.

    Task status messages are lists of the form ``[id, status, *details]``, as
    logged by :mod:`dep_tools.task`. Other messages, such as progress
    updates, are ignored. A later status for the same id replaces the
    earlier one.
    """

    def __init__(self, store: ObjectStore, itempath: S3ItemPath):
        """
        Args:
            store: The store for the bucket of `itempath`.
            itempath: Names the task outputs. A copy is kept, since some
                scripts change its time while the task runs.
        """
        super().__init__()
        self._store = store
        self._itempath = copy(itempath)
        # The handler is created when a task starts
        self._start_time = _now()

    def emit(self, record: LogRecord) -> None:
        # A failure is reported, not raised, so it can't fail a task that
        # finished or hide the error that a failed task is logging
        try:
            self._write_status(record)
        except Exception:
            self.handleError(record)

    def _write_status(self, record: LogRecord) -> None:
        """Write the status in `record`, if it holds one."""
        if not isinstance(record.msg, list):
            return
        task_id, status, *details = record.msg
        action = dict(
            {
                "@context": "https://schema.org",
                "@type": "CreateAction",
                "name": record.name,
                # Formatted as in the file name, e.g. "063_019"
                "identifier": self._itempath._format_item_id(task_id, join_str="_"),
                "startTime": self._start_time,
                "endTime": _now(),
            },
            **_outcome(status, details),
        )
        obstore.put(
            self._store,
            status_path(self._itempath, task_id),
            json.dumps(action).encode(),
        )


def status_store(itempath: S3ItemPath) -> ObjectStore:
    """The store for the status files of the tasks named by `itempath`."""
    return s3_store(itempath.bucket, REGION)


def status_path(itempath: S3ItemPath, task_id) -> str:
    """The status file of `task_id`, next to its STAC Item."""
    return itempath.path(task_id, ext=".status.json")


def read_statuses(
    store: ObjectStore, itempath: S3ItemPath, task_ids: list
) -> pd.DataFrame:
    """Read the status files of `task_ids`, skipping those without one.

    Returns:
        A DataFrame indexed by task id, with an `actionStatus` column.
    """
    actions = asyncio.run(
        _read_all(store, [status_path(itempath, i) for i in task_ids])
    )
    found = [
        (task_id, action["actionStatus"])
        for task_id, action in zip(task_ids, actions)
        if action is not None
    ]
    index = pd.Index([task_id for task_id, _ in found], tupleize_cols=False)
    return pd.DataFrame({"actionStatus": [status for _, status in found]}, index=index)


def remove_done_tasks(
    tasks: pd.DataFrame, statuses: pd.DataFrame, retry_errors: bool = True
) -> pd.DataFrame:
    """Remove tasks which do not need to run again.

    Args:
        tasks: The tasks, indexed by task id.
        statuses: The task statuses, as returned by :func:`read_statuses`.
        retry_errors: Whether to keep tasks which failed. If false, every
            task with a status is removed.

    Returns:
        The rows of `tasks` which should run.
    """
    if retry_errors:
        statuses = statuses.loc[statuses.actionStatus == COMPLETED]
    return tasks.loc[~tasks.index.isin(statuses.index)]


def _outcome(status: str, details: list) -> dict:
    """The schema.org fields describing the result of a task."""
    if status == "complete":
        paths = details[0] if details else []
        return dict(actionStatus=COMPLETED, result=list(paths))
    if status in NO_OUTPUT_STATUSES:
        return dict(actionStatus=COMPLETED, result=[], description=status)
    # Some dep-tools messages include an empty list of paths before the error
    message = "; ".join(
        _describe(detail) for detail in details if detail not in ([], None)
    )
    return dict(
        actionStatus=FAILED,
        error={"@type": "Thing", "name": status, "description": message},
    )


async def _read_all(
    store: ObjectStore, paths: list[str], concurrency: int = 64
) -> list[dict | None]:
    """Read JSON files at `paths`, `concurrency` at a time. Missing files
    are returned as None."""
    semaphore = asyncio.Semaphore(concurrency)

    async def read(path: str) -> dict | None:
        async with semaphore:
            try:
                result = await obstore.get_async(store, path)
            except FileNotFoundError:
                return None
            return json.loads(bytes(await result.bytes_async()))

    return await asyncio.gather(*map(read, paths))


def _describe(detail) -> str:
    # Include the type of errors, since some have no message, e.g. TimeoutError()
    if isinstance(detail, BaseException):
        return f"{type(detail).__name__}: {detail}".removesuffix(": ")
    return str(detail)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

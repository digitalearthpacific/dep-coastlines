import json
from logging import INFO, Logger

import obstore
import pandas as pd
import pytest
from obstore.store import LocalStore, MemoryStore

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.task_status import (
    COMPLETED,
    FAILED,
    StatusHandler,
    read_statuses,
    remove_done_tasks,
    status_path,
)

TILE = (63, 19)


@pytest.fixture
def store() -> MemoryStore:
    return MemoryStore()


@pytest.fixture
def itempath():
    return coastlineItemPath("coastlines/interim/mosaic", "0.9.0", "1999/2025")


@pytest.fixture
def logger(store, itempath) -> Logger:
    logger = Logger("coastlines/interim/mosaic", level=INFO)
    logger.addHandler(StatusHandler(store, itempath))
    return logger


def _read(store, path) -> dict:
    return json.loads(bytes(obstore.get(store, path).bytes()))


def test_status_file_is_next_to_the_stac_item(itempath):
    assert status_path(itempath, TILE) == itempath.stac_path(TILE).replace(
        ".stac-item.json", ".status.json"
    )


def test_complete_is_a_completed_action_with_results(store, itempath, logger):
    logger.info([TILE, "complete", ["a.tif", "b.tif"]])
    action = _read(store, status_path(itempath, TILE))
    assert action["@context"] == "https://schema.org"
    assert action["@type"] == "CreateAction"
    assert action["name"] == "coastlines/interim/mosaic"
    assert action["identifier"] == "063_019"
    assert action["actionStatus"] == COMPLETED
    assert action["result"] == ["a.tif", "b.tif"]
    assert action["startTime"] <= action["endTime"]


def test_no_output_is_completed_without_results(store, itempath, logger):
    logger.error([TILE, "no output from processor"])
    action = _read(store, status_path(itempath, TILE))
    assert action["actionStatus"] == COMPLETED
    assert action["result"] == []
    assert action["description"] == "no output from processor"


def test_error_is_a_failed_action(store, itempath, logger):
    # dep-tools' MultiAreaTask logs an empty list of paths before the error
    logger.error([TILE, "error", [], ValueError("bad read")])
    action = _read(store, status_path(itempath, TILE))
    assert action["actionStatus"] == FAILED
    assert action["error"] == {
        "@type": "Thing",
        "name": "error",
        "description": "ValueError: bad read",
    }


def test_error_without_a_message_is_described_by_its_type(store, itempath, logger):
    logger.error([TILE, "load error", TimeoutError()])
    action = _read(store, status_path(itempath, TILE))
    assert action["error"]["description"] == "TimeoutError"


def test_progress_messages_are_not_statuses(store, itempath, logger):
    logger.info("Preparing to load data")
    assert read_statuses(store, itempath, [TILE]).empty


def test_a_status_that_cant_be_written_does_not_raise(itempath, tmp_path, capsys):
    # A store under a file can't have files written to it
    (tmp_path / "not_a_folder").touch()
    store = LocalStore(tmp_path / "not_a_folder", mkdir=False)
    logger = Logger("coastlines/interim/mosaic", level=INFO)
    logger.addHandler(StatusHandler(store, itempath))
    logger.error([TILE, "error", "the real error"])
    # Reported to stderr as logging handlers do, not raised
    assert "Logging error" in capsys.readouterr().err


def test_changing_the_itempath_time_does_not_move_the_status(store, itempath, logger):
    # create_mosaic.py changes the time for each year it writes
    itempath.time = "2023"
    logger.info([TILE, "complete", []])
    itempath.time = "1999_2025"
    assert _read(store, status_path(itempath, TILE))["actionStatus"] == COMPLETED


def test_later_status_replaces_earlier(store, itempath, logger):
    logger.error([TILE, "load error", "timeout"])
    logger.info([TILE, "complete", []])
    statuses = read_statuses(store, itempath, [TILE])
    assert statuses.actionStatus.to_list() == [COMPLETED]


def test_read_statuses_skips_tasks_without_one(store, itempath, logger):
    logger.info([TILE, "complete", []])
    statuses = read_statuses(store, itempath, [TILE, (64, 19)])
    assert statuses.index.to_list() == [TILE]


@pytest.fixture
def tasks() -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples(
        [(1, 1), (2, 2), (3, 3), (4, 4)], names=["column", "row"]
    )
    return pd.DataFrame(index=index)


@pytest.fixture
def statuses(store, itempath, logger, tasks) -> pd.DataFrame:
    logger.info([(1, 1), "complete", []])
    logger.error([(2, 2), "no output from processor"])
    logger.error([(3, 3), "load error", "timeout"])
    return read_statuses(store, itempath, tasks.index.to_list())


def test_remove_done_tasks_retries_errors(tasks, statuses):
    remaining = remove_done_tasks(tasks, statuses, retry_errors=True)
    assert remaining.index.to_list() == [(3, 3), (4, 4)]


def test_remove_done_tasks_without_retrying_errors(tasks, statuses):
    remaining = remove_done_tasks(tasks, statuses, retry_errors=False)
    assert remaining.index.to_list() == [(4, 4)]


def test_remove_done_tasks_with_no_statuses(store, itempath, tasks):
    statuses = read_statuses(store, itempath, tasks.index.to_list())
    remaining = remove_done_tasks(tasks, statuses)
    assert remaining.index.equals(tasks.index)

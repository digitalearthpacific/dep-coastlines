import json

import print_tasks
import pytest
from typer import Typer
from typer.testing import CliRunner, Result

from dep_coastlines.config import (
    MOSAIC_DATASET_ID,
    MOSAIC_DATETIME,
    MOSAIC_VERSION,
    VECTOR_DATASET_ID,
    VECTOR_VERSION,
)


def test_task_params_groups_by_period():
    params = print_tasks._task_params(
        periods=["2000", "2001"],
        get_ids=lambda period: [(10, 20), (11, 21)],
    )
    assert params == [
        {"column": 10, "row": 20, "datetime": "2000"},
        {"column": 11, "row": 21, "datetime": "2000"},
        {"column": 10, "row": 20, "datetime": "2001"},
        {"column": 11, "row": 21, "datetime": "2001"},
    ]


def test_task_params_asks_for_each_period_once():
    seen = []

    def get_ids(period):
        seen.append(period)
        return []

    assert print_tasks._task_params(["2000", "2001"], get_ids) == []
    assert seen == ["2000", "2001"]


# The command-line tests below run the real command, so they replace
# _get_ids, the only step that reads from S3.


@pytest.fixture
def get_ids_calls(monkeypatch) -> list[tuple[str, dict]]:
    calls = []

    def fake_get_ids(datetime, **kwargs):
        calls.append((datetime, kwargs))
        return [(1, 2)]

    monkeypatch.setattr(print_tasks, "_get_ids", fake_get_ids)
    return calls


def _invoke(*args: str) -> list[dict]:
    return _run("--dataset-id", "ds", "--version", "v1", *args)


def _run(*args: str) -> list[dict]:
    result = _cli_result(*args)
    assert result.exit_code == 0, result.output
    return json.loads(result.output)


def _cli_result(*args: str) -> Result:
    app = Typer()
    app.command()(print_tasks.print_ids)
    return CliRunner().invoke(app, list(args))


def test_print_ids_expands_year_range(get_ids_calls):
    _invoke("--datetime", "2000_2002")
    assert [period for period, _ in get_ids_calls] == ["2000", "2001", "2002"]


def test_print_ids_passes_slash_range_through(get_ids_calls):
    _invoke("--datetime", "2000/2024")
    assert [period for period, _ in get_ids_calls] == ["2000/2024"]


def test_print_ids_defaults(get_ids_calls):
    _invoke("--datetime", "2000")
    assert get_ids_calls[0][1] == {
        "version": "v1",
        "dataset_id": "ds",
        "skip_completed": True,
        "retry_errors": True,
    }


def test_print_ids_booleans_are_false_only_for_exact_false(get_ids_calls):
    _invoke(
        "--datetime",
        "2000",
        "--retry-errors",
        "False",
        "--skip-completed",
        "false",
    )
    kwargs = get_ids_calls[0][1]
    assert kwargs["retry_errors"] is False
    # Only the exact string "False" is false
    assert kwargs["skip_completed"] is True


def test_print_ids_writes_json(get_ids_calls):
    assert _invoke("--datetime", "2000") == [
        {"column": 1, "row": 2, "datetime": "2000"}
    ]


def test_print_ids_takes_mosaic_version_and_period_from_config(get_ids_calls):
    _run("--dataset-id", MOSAIC_DATASET_ID)
    period, kwargs = get_ids_calls[0]
    assert period == MOSAIC_DATETIME
    assert kwargs["version"] == MOSAIC_VERSION


def test_print_ids_keeps_given_values_over_config(get_ids_calls):
    _run("--dataset-id", VECTOR_DATASET_ID, "--datetime", "2000")
    period, kwargs = get_ids_calls[0]
    assert period == "2000"
    assert kwargs["version"] == VECTOR_VERSION


def test_print_ids_needs_values_for_unknown_dataset(get_ids_calls):
    result = _cli_result("--dataset-id", "ds")
    assert isinstance(result.exception, ValueError)

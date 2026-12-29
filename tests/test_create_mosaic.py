from datetime import datetime

import pytest
from create_mosaic import ItemFilterer, _run_single_task, is_written, mosaic_periods
from dep_tools.exceptions import EmptyCollectionError
from dep_tools.task import AwsStacTask
from pystac import Item

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.config import MOSAIC_DATASET_ID


def _item(id: str, dt: datetime | None) -> Item:
    # pystac requires start/end datetimes when datetime is None
    props = (
        {}
        if dt is not None
        else {
            "start_datetime": "2000-01-01T00:00:00Z",
            "end_datetime": "2000-12-31T00:00:00Z",
        }
    )
    return Item(id, None, None, dt, props)


@pytest.fixture
def items() -> list[Item]:
    return [_item(f"i{year}", datetime(year, 6, 1)) for year in range(1999, 2004)]


def _ids(filterer: ItemFilterer) -> list[str]:
    return [item.id for item in filterer.search()]


def test_filter_single_year(items):
    assert _ids(ItemFilterer(items, "2003")) == ["i2003"]


def test_filter_year_range_is_inclusive(items):
    assert _ids(ItemFilterer(items, "2000/2002")) == ["i2000", "i2001", "i2002"]


def test_filter_skips_items_without_datetime(items):
    items.append(_item("no_datetime", None))
    assert _ids(ItemFilterer(items, "2000")) == ["i2000"]


def test_filter_raises_when_nothing_matches(items):
    with pytest.raises(EmptyCollectionError):
        ItemFilterer(items, "2010")


class _FakeTask(AwsStacTask):
    def __init__(self, result):
        self._result = result

    def run(self):
        return self._result


def test_run_single_task_wraps_a_single_path():
    assert _run_single_task(_FakeTask("a.tif")) == ["a.tif"]


def test_run_single_task_keeps_a_list_of_paths():
    assert _run_single_task(_FakeTask(["a.tif", "b.tif"])) == ["a.tif", "b.tif"]


def test_mosaic_periods_defaults_to_all_years():
    assert mosaic_periods("2000/2002") == [
        "2000",
        "2001",
        "2002",
        "1999/2001",
        "2000/2002",
        "2001/2003",
    ]


def test_mosaic_periods_limits_to_selected_years():
    assert mosaic_periods("1999/2026", "2025_2026") == [
        "2025",
        "2026",
        # Centred on the year before, since it also holds 2025 scenes
        "2023/2025",
        "2024/2026",
        "2025/2027",
    ]


def test_mosaic_periods_stays_within_the_period():
    assert mosaic_periods("1999/2026", "1999") == ["1999", "1998/2000"]


def test_mosaic_periods_rejects_years_outside_the_period():
    with pytest.raises(ValueError, match="2027"):
        mosaic_periods("1999/2026", "2026_2027")


def test_mosaic_periods_treats_empty_years_as_all_years():
    # Argo passes an empty string when no years are given
    assert mosaic_periods("2000", "") == mosaic_periods("2000")


@pytest.mark.aws
def test_is_written_finds_an_existing_period(existing_mosaic_version):
    itempath = coastlineItemPath(MOSAIC_DATASET_ID, existing_mosaic_version, "2021")
    assert is_written(itempath, (63, 19))


@pytest.mark.aws
def test_is_written_is_false_for_a_missing_period(existing_mosaic_version):
    itempath = coastlineItemPath(MOSAIC_DATASET_ID, existing_mosaic_version, "1900")
    assert not is_written(itempath, (63, 19))

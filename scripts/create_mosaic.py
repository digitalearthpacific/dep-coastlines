"""Calculate annual mosaics for the given areas and times and save to s3."""

from collections.abc import Iterable
from typing import Annotated, cast

import boto3
import geopandas as gpd
from dask.distributed import Client, get_client
from dep_tools.aws import object_exists
from dep_tools.exceptions import EmptyCollectionError, NoOutputError
from dep_tools.namers import S3ItemPath
from dep_tools.parsers import bool_parser, datetime_parser
from dep_tools.processors import XrPostProcessor
from dep_tools.searchers import LandsatPystacSearcher, Searcher
from dep_tools.stac_utils import use_alternate_s3_href
from dep_tools.task import AwsStacTask
from dep_tools.writers import AwsDsCogWriter
from odc.geo.types import AnchorEnum
from odc.stac import configure_s3_access
from pystac import Item
from pystac_client import Client as PystacClient
from rasterio.errors import RasterioIOError, WarpOperationError
from retry import retry
from typer import Option, run

from dep_coastlines.common import (
    coastlineItemPath,
    coastlineLogger,
)
from dep_coastlines.config import MOSAIC_DATASET_ID, MOSAIC_DATETIME, MOSAIC_VERSION
from dep_coastlines.grid import buffered_grid
from dep_coastlines.io import ProjOdcLoader
from dep_coastlines.raster.mosaic import MosaicProcessor
from dep_coastlines.tide_utils import tides_for_items
from dep_coastlines.time_utils import (
    composite_from_years,
)


def process_id(
    task_id: tuple[int, int],
    version: str = MOSAIC_VERSION,
    datetime: str = MOSAIC_DATETIME,
    dataset_id: str = MOSAIC_DATASET_ID,
    load_before_write: bool = True,
    fail_on_read_error: bool = True,
    years: str | None = None,
    overwrite: bool = False,
) -> None:
    """Calculate annual and three-year tide-corrected mosaics.

    Args:
        task_id: The DE Pacific tile id for the given task.
        version: The version of the output mosaic data.
        datetime: A string of the form "year" or "year1/year2" which indicates
            the year or the start and end year of the desired mosaics. The entire
            period of record should be processed at one time, since tidal
            filtering is based on the full time-series of tide data.
        dataset_id: The dataset identifier for the output.
        load_before_write: Should the output dataset be loaded into memory
            before writing? Passed to :class:`dep_tools.loaders.OdcLoader`.
        fail_on_read_error: Should the process fail on a read error? Passed
            as the `"fail_on_error"` argument to :func:`odc.stac.load`.
        years: The years to write mosaics for, as "<year>" or
            "<year 1>_<year 2>". Each year gets an annual and a three-year
            mosaic centred on it. Tides are still modelled over all of
            `datetime`. Defaults to every year in `datetime`.
        overwrite: Whether to replace mosaics which already exist.
    """
    loader = ProjOdcLoader(
        # Small spatial chunks, so the median over time only needs every scene
        # of one block in memory, not of the whole tile
        chunks=dict(band=1, time=1, x=1024, y=1024),
        resampling={"qa_pixel": "nearest", "*": "cubic"},
        fail_on_error=fail_on_read_error,
        bands=["qa_pixel", "nir08", "swir16", "swir22", "red", "blue", "green"],
        clip_to_areas=False,
        dtype="float32",
        anchor=AnchorEnum.CENTER,
    )

    area = buffered_grid().loc[[task_id]]

    namer = coastlineItemPath(dataset_id, version, datetime)
    logger = coastlineLogger(namer, dataset_id=dataset_id)
    post_processor = XrPostProcessor(
        convert_to_int16=False,
        extra_attrs=dict(dep_version=version),
    )

    writer = AwsDsCogWriter(
        itempath=namer, overwrite=overwrite, load_before_write=load_before_write
    )

    try:
        paths = _process_all_years(
            all_time=datetime,
            years=years,
            overwrite=overwrite,
            area=area,
            itempath=namer,
            post_processor=post_processor,
            id=task_id,
            loader=loader,
            writer=writer,
            logger=logger,
        )
    except Exception as e:
        logger.error([task_id, "error", e])
        raise

    logger.info([task_id, "complete", paths])


def _process_all_years(
    area: gpd.GeoDataFrame,
    all_time: str,
    itempath: S3ItemPath,
    years: str | None = None,
    overwrite: bool = False,
    **kwargs,
) -> list[str]:
    """Process the requested years of data & write the output to S3.

    Args:
        area: The target area.
        all_time: As for :func:`process_id`.
        itempath: The ItemPath for the output.
        years: As for :func:`process_id`.
        overwrite: As for :func:`process_id`. If false, periods whose STAC
            Item already exists are skipped.
        **kwargs: Passed to :class:`dep_tools.task.AwsStacTask`.

    Returns:
        A list of paths written to S3.

    """
    client = PystacClient.open(
        "https://landsatlook.usgs.gov/stac-server",
        modifier=use_alternate_s3_href,
    )

    items = LandsatPystacSearcher(
        search_intersecting_pathrows=True,
        datetime=all_time,
        client=client,
        collections=["landsat-c2l2-sr"],
    ).search(area)

    tides = tides_for_items(items, area)
    processor = MosaicProcessor(
        tides,
        mask_clouds=True,
        send_area_to_processor=True,
    )

    paths = []
    for year in mosaic_periods(all_time, years):
        configure_s3_access(cloud_defaults=True, requester_pays=True)
        itempath.time = year.replace("/", "_")
        # The writer computes a period before checking whether it exists, so
        # check first. Retries then don't redo finished periods.
        if not overwrite and is_written(itempath, kwargs["id"]):
            continue
        try:
            paths += _run_single_task(
                AwsStacTask(
                    itempath=itempath,
                    area=area,
                    processor=processor,
                    searcher=ItemFilterer(items, year),
                    # Date the STAC Item by the whole period, not the scenes found
                    period=year,
                    **kwargs,
                )
            )
        except (EmptyCollectionError, NoOutputError):
            continue
        finally:
            _restart_dask_workers()

    return paths


def _restart_dask_workers() -> None:
    """Restart the dask workers, if there is a client.

    Worker memory grows from one period to the next and is not released, so
    starting each period with fresh workers keeps the peak to one period's.
    """
    try:
        client = get_client()
    except ValueError:
        return
    client.restart()


# Enable retries for each task in case of network instability.
@retry(
    (WarpOperationError, RasterioIOError),
    tries=5,
    delay=60,
    backoff=2,
    max_delay=480,
)
def _run_single_task(task: AwsStacTask) -> list[str]:
    """Run a single task, retrying on read or warp errors.

    Args:
        task: The task to run.

    Returns:
        A list of paths written to S3.

    """
    result = task.run()
    # Writers may return a single path or a list of paths.
    return [result] if isinstance(result, str) else list(result)


def is_written(itempath: S3ItemPath, item_id: tuple[int, int]) -> bool:
    """Whether the mosaic for `itempath`'s period is finished.

    The STAC Item is written after the data, so its presence means the whole
    period was written.

    Args:
        itempath: The ItemPath, with `time` set to the period.
        item_id: The tile id.

    Returns:
        True if the STAC Item exists.
    """
    return object_exists(itempath.bucket, itempath.stac_path(item_id).lstrip("/"))


def mosaic_periods(all_time: str, years: str | None = None) -> list[str]:
    """List the annual and three-year periods to make mosaics for.

    Args:
        all_time: As for :func:`process_id`.
        years: As for :func:`process_id`.

    Returns:
        Each year, followed by each three-year range centred on a year,
        e.g. ["2025", "2026", "2024/2026", "2025/2027"]. When `years` is
        given, the three-year range centred on the year before it is added
        too, since that also holds the first year's scenes.

    Raises:
        ValueError: If any of `years` is outside `all_time`.
    """
    all_years = datetime_parser(all_time.replace("/", "_"))
    if not years:
        return composite_from_years(all_years, [1, 3])

    selected = datetime_parser(years.replace("/", "_"))
    outside = sorted(set(selected) - set(all_years))
    if outside:
        raise ValueError(f"Years {outside} are outside the period {all_time}.")

    year_before = str(int(selected[0]) - 1)
    three_year_centres = ([year_before] if year_before in all_years else []) + selected
    return selected + composite_from_years(three_year_centres, 3)


class ItemFilterer(Searcher):
    """A Searcher which filters a list of items by the given year.

    This is a bit of a mis-use of the Searcher paradigm, but allows
    us to avoid performing another STAC search just to find items
    we have already found when creating the tide data.
    """

    def __init__(self, items: Iterable[Item], year: str):
        """Create the object.

        Args:
            items: A list of STAC Items, containing data for a certain
                area for the full analysis time.
            year: A string in the format "<year>" or "<year>/<year>" containing
                the years we need.
        """
        years = datetime_parser(year.replace("/", "_"))
        self._items = [
            item
            for item in items
            if item.datetime is not None and str(item.datetime.year) in years
        ]

        if len(self._items) == 0:
            raise EmptyCollectionError

    # The base class's abstract search() has no return annotation, so pyright
    # infers None for it.
    def search(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, area=None
    ) -> list[Item]:
        """Perform the filter.

        Args:
            area: Ignored; kept to match the Searcher interface.

        Returns:
            The STAC Items that fall within the requested year(s).

        """
        return self._items


def main(
    column: Annotated[str, Option()],
    row: Annotated[str, Option()],
    version: str = MOSAIC_VERSION,
    datetime: str = MOSAIC_DATETIME,
    dataset_id: str = MOSAIC_DATASET_ID,
    load_before_write: Annotated[str, Option(parser=bool_parser)] = "True",
    fail_on_read_error: Annotated[str, Option(parser=bool_parser)] = "True",
    years: str | None = None,
    overwrite: Annotated[str, Option(parser=bool_parser)] = "False",
):
    """Process a single tile of data.

    Boolean options take "True" or "False" (as Argo passes them); they are
    false only for the exact string "False".

    Args:
        row: The row of the DE Pacific tile.
        column: The column of the DE Pacific tile.
        version: The version of the output mosaic data.
        datetime: As for :func:`process_id`.
        dataset_id: As for :func:`process_id`.
        load_before_write: As for :func:`process_id`.
        fail_on_read_error: As for :func:`process_id`.
        years: As for :func:`process_id`.
        overwrite: As for :func:`process_id`.
    """
    configure_s3_access(cloud_defaults=True, requester_pays=True)
    boto3.setup_default_session()
    with Client():
        process_id(
            (int(column), int(row)),
            version,
            datetime=datetime,
            dataset_id=dataset_id,
            # bool_parser has already turned these into booleans
            load_before_write=cast(bool, load_before_write),
            fail_on_read_error=cast(bool, fail_on_read_error),
            years=years,
            overwrite=cast(bool, overwrite),
        )


if __name__ == "__main__":
    run(main)

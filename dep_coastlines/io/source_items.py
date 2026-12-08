"""Lists of the Landsat scenes that outputs were made from.

Each mosaic's STAC Item has a "source-items" asset: a stac-geoparquet file of
the Landsat STAC Items it was made from (written by
:func:`dep_tools.stac_utils.get_stac_item`). The coastlines and continental
outputs combine these into lists of their own.
"""

import warnings
from collections.abc import Iterable

import rustac
from pystac import Item

SOURCE_ITEMS_ASSET = "source-items"
"""The asset name of a STAC Item's list of source items, as used by dep-tools."""


def landsat_source_items(mosaic_items: Iterable[Item]) -> list[dict]:
    """The Landsat scenes that the given mosaics were made from.

    Args:
        mosaic_items: The STAC Items of the mosaics. A warning is given for
            any without a list of Landsat scenes, such as mosaics made
            before version 0.9.

    Returns:
        The Landsat STAC Items, as dicts, without repeats.
    """
    hrefs = []
    missing = []
    for item in mosaic_items:
        asset = item.assets.get(SOURCE_ITEMS_ASSET)
        if asset is None:
            missing.append(item.id)
        else:
            hrefs.append(asset.href)
    if missing:
        warnings.warn(f"These mosaics have no list of Landsat scenes: {missing}")
    return combine_source_items(hrefs)


def combine_source_items(hrefs: Iterable[str]) -> list[dict]:
    """Read and combine stac-geoparquet files of STAC Items.

    Args:
        hrefs: The paths or URLs of the files.

    Returns:
        The STAC Items, as dicts. Where files share an item, only the first
        is kept.
    """
    items: dict[str, dict] = {}
    for href in hrefs:
        for item in rustac.read_sync(href, set_self_link=False)["features"]:
            items.setdefault(item["id"], item)
    return list(items.values())

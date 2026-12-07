import warnings
from collections.abc import Sequence

import odc.stac
import xarray as xr
from dep_tools.loaders import Loader
from dep_tools.namers import GenericItemPath
from dep_tools.parsers import datetime_parser
from pystac import Item

from dep_coastlines.common import coastlineItemPath
from dep_coastlines.config import HTTPS_PREFIX, MOSAIC_DATASET_ID, MOSAIC_VERSION
from dep_coastlines.raster.water_indices import mndwi, ndwi, nirwi, twndwi
from dep_coastlines.time_utils import composite_from_years


class MultiyearMosaicLoader(Loader):
    """Load raster mosaics for multiple years and composite lengths."""

    def __init__(
        self,
        start_year: int,
        end_year: int,
        years_per_composite: Sequence[int] | int = (1, 3),
        version: str = MOSAIC_VERSION,
    ):
        """Initialize the loader.

        Args:
            start_year: The first year.
            end_year: The last year.
            years_per_composite: An integer or sequence of integers.
            version: The version identifier.
        """
        super().__init__()
        self._datetime = f"{start_year}_{end_year}"
        self._version = version
        self._years_per_composite = sorted(
            [years_per_composite]
            if isinstance(years_per_composite, int)
            else years_per_composite
        )

    def _load_composite_set(self, area, years_per_composite) -> xr.Dataset:
        dss: list[xr.Dataset] = []
        for datetime in composite_from_years(
            datetime_parser(self._datetime), years_per_composite
        ):
            itempath = coastlineItemPath(
                dataset_id=MOSAIC_DATASET_ID,
                version=self._version,
                time=datetime.replace("/", "_"),
            )
            loader = MosaicLoader(itempath=itempath)
            ds = loader.load(area)
            if ds is not None:
                dss.append(ds.assign_coords({"year": datetime}))

        output = xr.concat(dss, dim="year")
        # Calculate different water indices
        output["twndwi"] = twndwi(output)
        output["mndwi"] = mndwi(output)
        output["ndwi"] = ndwi(output)
        output["nirwi"] = nirwi(output)
        if years_per_composite > 1:
            output = _set_year_to_middle_year(output)

        return output

    # The dep_tools base method is unannotated, so pyright infers it returns None
    def load(  # pyright: ignore[reportIncompatibleMethodOverride]
        self, areas
    ) -> xr.Dataset | list[xr.Dataset]:
        """Load the data.

        :class:`MosaicLoader` loads data for each year of each composite length.

        Args:
            areas: Passed to :func:`MosaicLoader.load()`.

        Returns:
            A single Dataset if one composite length was requested, otherwise
            a list of Datasets ordered from shortest to longest composite.
        """
        composite_sets = [
            self._load_composite_set(areas, years_per_composite)
            for years_per_composite in self._years_per_composite
        ]
        return composite_sets[0] if len(composite_sets) == 1 else composite_sets


class MosaicLoader(Loader):
    def __init__(self, itempath: GenericItemPath):
        super().__init__()
        self._itempath = itempath

    def load(self, areas):  # pyright: ignore[reportIncompatibleMethodOverride]
        item_id = areas.index.to_numpy()[0]
        stac_path = self._itempath.stac_path(item_id)
        try:
            stac_item = Item.from_file(f"{HTTPS_PREFIX}/{stac_path}")
        except Exception as e:
            warnings.warn("error from when loading stac item: {}".format(e))
            return None

        output = odc.stac.load([stac_item], chunks=dict(x=2048, y=2048)).squeeze()

        output[
            [
                k
                for k in map(str, output.keys())
                if not (k.endswith("mad") or k.endswith("stdev") or k == "count")
            ]
        ] /= 10_000

        return output


def _set_year_to_middle_year(ds: xr.Dataset) -> xr.Dataset:
    """For an xarray Dataset with a "year" coordinate with format YYYY/YYYY+2
    (e.g. 2021/2023), the year is set to the midpoint (2022 in this example)
    """
    edge_years = [year.split("/") for year in ds.year.to_numpy()]
    ds["year"] = [str((int(start) + int(end)) // 2) for start, end in edge_years]
    return ds

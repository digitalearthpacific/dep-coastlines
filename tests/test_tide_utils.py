import numpy as np
import pandas as pd
import pytest
import pyTMD.io
import xarray as xr
from eo_tides.model import model_tides
from pyproj import CRS

from dep_coastlines.config import TIDE_MODEL
from dep_coastlines.tide_utils import filter_by_tides, tides_for_area

TIDE_DIRECTORY = "data/raw/tidal_models"


class TestTideUtils:
    @pytest.fixture(scope="class")
    def tides(self, tile_area) -> xr.DataArray:
        return tides_for_area(tile_area, "2021/2022")

    def test_tides_for_area(self, tides, tile_area):
        assert isinstance(tides, xr.DataArray)
        assert tides.dims == ("time", "y", "x")
        assert tides.odc.crs == CRS(tile_area.epsg.iloc[0])

    def test_tides_are_low_resolution(self, tides):
        assert tides.odc.geobox.resolution.x == 3300

    def test_tide_times_are_strings(self, tides):
        assert tides.time.dtype.kind == "U"
        assert all(time.startswith(("2021", "2022")) for time in tides.time.values)

    def test_tide_model_is_ocean_tide(self):
        # The load tide model also runs without error, but is only a few cm
        # (see issue #59)
        model = pyTMD.io.model(TIDE_DIRECTORY, format="netcdf").elevation(TIDE_MODEL)
        assert model.variable == "tide_ocean"

        # Jaluit, where the ocean tide range is well over 1 m
        tides = model_tides(
            x=169.6,
            y=5.9,
            time=pd.date_range("2021-01-01", periods=8, freq="3h"),
            model=TIDE_MODEL,
            directory=TIDE_DIRECTORY,
        )
        assert tides.tide_height.max() - tides.tide_height.min() > 1.0


class TestFilterByTides:
    """Tides are the same across the area at each time. Their range is
    -2 to 2 m, so heights within 1 m (a quarter of the range) of 0 are kept."""

    # The last tide time is not in the data, and the last data time has no tide
    tide_times = pd.date_range("2021-01-01", periods=5, freq="D")
    data_times = tide_times[:4].append(pd.DatetimeIndex(["2021-01-10"]))
    tide_heights = [-2.0, -0.5, 0.5, 2.0, 0.0]

    @pytest.fixture
    def tides_lr(self) -> xr.DataArray:
        heights = xr.DataArray(
            self.tide_heights, dims="time", coords=dict(time=self.tide_times)
        )
        return (
            heights.expand_dims(y=[10.0, 0.0], x=[0.0, 10.0])
            .transpose("time", "y", "x")
            .copy()
        )

    @pytest.fixture
    def ds(self) -> xr.Dataset:
        values = np.ones((len(self.data_times), 3, 3))
        return xr.Dataset(
            dict(red=(("time", "y", "x"), values)),
            coords=dict(time=self.data_times, y=[8.0, 5.0, 2.0], x=[2.0, 5.0, 8.0]),
        )

    def test_keeps_in_range_times_unchanged(self, ds, tides_lr):
        filtered = filter_by_tides(ds, tides_lr).compute()
        assert list(filtered.time.values) == list(self.tide_times[[1, 2]].values)
        assert (filtered.red == 1).all()

    def test_masks_pixels_outside_the_range(self, ds, tides_lr):
        # Raise the tide at one corner of the second time well out of range.
        # This widens the range to 5 m, so the cutoffs become +-1.25 m.
        tides_lr[1, 0, 0] = 3.0
        filtered = filter_by_tides(ds, tides_lr).compute()
        first_time = filtered.red.isel(time=0)
        assert first_time.isnull().any()
        assert first_time.notnull().any()

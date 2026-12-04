import pytest
import xarray as xr

from dep_coastlines.raster.mosaic import MosaicProcessor

TIDES = xr.DataArray([0.0], dims="time")


def test_mosaic_processor_always_scales():
    assert MosaicProcessor(TIDES).scale_and_offset
    assert MosaicProcessor(TIDES, scale_and_offset=True).scale_and_offset


def test_mosaic_processor_rejects_unscaled_data():
    with pytest.raises(ValueError, match="scale_and_offset cannot be False"):
        MosaicProcessor(TIDES, scale_and_offset=False)

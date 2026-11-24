"""compare_fields: area-weighted differences per step, and refusal to compare misaligned times."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from aiwq.portcheck import compare_fields


def _field(values, times):
    lat, lon = np.array([-60.0, 0.0, 60.0]), np.arange(4) * 90.0
    return xr.DataArray(
        values, coords={"time": times, "latitude": lat, "longitude": lon}, dims=["time", "latitude", "longitude"]
    )


def test_identical_fields_have_zero_difference():
    times = pd.date_range("2026-10-22T06", periods=2, freq="6h")
    old = _field(np.random.default_rng(0).normal(size=(2, 3, 4)), times)
    table = compare_fields(old.copy(), old)
    assert (table["rms_diff"] == 0).all() and (table["rel_rms"] == 0).all()
    assert list(table.index) == list(times)


def test_uniform_offset_gives_that_rms_and_max():
    times = pd.date_range("2026-10-22T06", periods=1, freq="6h")
    old = _field(np.random.default_rng(1).normal(size=(1, 3, 4)), times)
    table = compare_fields(old + 0.5, old)
    np.testing.assert_allclose(table["rms_diff"], 0.5)
    np.testing.assert_allclose(table["max_abs_diff"], 0.5)


def test_misaligned_times_are_rejected():
    old = _field(np.zeros((1, 3, 4)), pd.DatetimeIndex(["2026-10-22T06"]))
    new = _field(np.zeros((1, 3, 4)), pd.DatetimeIndex(["2026-10-22T12"]))
    with pytest.raises(ValueError, match="time mismatch"):
        compare_fields(new, old)

import numpy as np
import xarray as xr

from aiwq.calibrate import blend


def test_blend_keeps_sum_and_limits():
    p = xr.DataArray(np.array([[0.6], [0.1], [0.1], [0.1], [0.1]]), dims=("quintile", "x"))
    assert np.allclose(blend(p, 1.0), p)
    assert np.allclose(blend(p, 0.0), 0.2)
    assert np.allclose(blend(p, 0.4).sum("quintile"), 1.0)

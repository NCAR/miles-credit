import numpy as np
import pandas as pd
import xarray as xr

from aiwq.threshold_check import category, median, probabilities


def _grid(values, dims=("latitude", "longitude")):
    return xr.DataArray(np.asarray(values, dtype=float), dims=dims, coords={"latitude": [0.0], "longitude": [0.0, 1.5]})


def test_category_and_probabilities():
    edges = xr.DataArray(
        np.array([1.0, 2.0, 3.0, 4.0])[:, None, None] * np.ones((4, 1, 2)),
        dims=("quantile", "latitude", "longitude"),
        coords={"quantile": [0.2, 0.4, 0.6, 0.8], "latitude": [0.0], "longitude": [0.0, 1.5]},
    )
    assert category(_grid([[0.5, 4.0]]), edges).values.tolist() == [[0, 4]]
    members = xr.DataArray(
        np.array([0.5, 1.5, 2.5, 3.5]).reshape(4, 1, 1) * np.ones((4, 1, 2)),
        dims=("member", "latitude", "longitude"),
        coords={"member": pd.RangeIndex(4), "latitude": [0.0], "longitude": [0.0, 1.5]},
    )
    p = probabilities(members, edges)
    assert np.allclose(p.isel(latitude=0, longitude=0).values, [0.25, 0.25, 0.25, 0.25, 0.0])
    assert np.allclose(median(edges).values, 2.5)

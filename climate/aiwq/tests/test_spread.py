"""Spread curves on a synthetic ensemble with known variances."""

import numpy as np
import pandas as pd
import xarray as xr

from aiwq.spread import SETS, spread_curves


def test_spread_curves_sets_and_values():
    members = np.arange(1, 342)
    rng = np.random.default_rng(0)
    shape = (341, 3, 4, 6)
    # copy 1 of each group (unperturbed) varies a lot across groups; copies 2-11 stay close to their parent
    group = (members - 1) // 11
    parent = rng.normal(0, 10.0, size=(31, 3, 4, 6))
    data = parent[group] + np.where(((members - 1) % 11 == 0)[:, None, None, None], 0.0, rng.normal(0, 0.1, size=shape))
    ens = xr.Dataset(
        {"T850_daily": (("member", "day", "latitude", "longitude"), data)},
        coords={
            "member": members,
            "day": pd.date_range("2026-10-22", periods=3),
            "latitude": np.linspace(-60, 60, 4),
            "longitude": np.arange(6.0),
        },
    )
    curves = spread_curves(ens, fields={"T850_daily": ("T850", "K", 1.0)})
    assert list(curves.index) == [1, 2, 3]
    col = lambda s: curves[("T850 (K)", s)]  # noqa: E731
    assert set(n for _, n in curves.columns) == set(SETS)
    assert (col("RP around c00, 11") < 0.2).all() and (col("RP within group, mean of 31") < 0.2).all()
    assert (col("GEFS, 31 unperturbed") > 5).all() and (col("All 341") > 5).all()

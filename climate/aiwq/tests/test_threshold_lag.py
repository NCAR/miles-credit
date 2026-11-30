import cftime
import numpy as np
import pandas as pd
import xarray as xr

from aiwq.threshold_lag import best_lags, weekly_from_6h


def test_best_lags_picks_min_rms_and_hemispheric_crossing():
    lags = list(range(-3, 4))
    table = pd.DataFrame(
        {
            "pair": "cesm-vs-obs",
            "variable": "tas",
            "lag": lags,
            "nh": [2.0 - 0.5 * lag for lag in lags],  # NH offset falls with lag
            "sh": [-1.0 + 0.5 * lag for lag in lags],  # SH offset rises; they meet at lag +3
            "rms": [abs(lag - 1) + 1.0 for lag in lags],
        }
    )
    best = best_lags(table)["cesm-vs-obs tas"]
    assert best["min_rms"] == 1
    assert best["nh_equals_sh"] == 3


def test_weekly_from_6h_labels_windows_by_their_first_day():
    times = xr.date_range("2001-01-01", periods=4 * 20, freq="6h", calendar="noleap", use_cftime=True)
    # AIWQ day 3 Jan = 06, 12, 18 UTC on 3 Jan and 00 UTC on 4 Jan
    on = [cftime.DatetimeNoLeap(2001, 1, 3, h) for h in (6, 12, 18)] + [cftime.DatetimeNoLeap(2001, 1, 4, 0)]
    values = np.array([1.0 if t in on else 0.0 for t in times])
    da = xr.DataArray(values[:, None, None], dims=("time", "latitude", "longitude"), coords={"time": times})
    mean = weekly_from_6h(da, "mean").squeeze()
    assert np.isclose(mean.sel(dayofyear=3), 1 / 7)  # week 3-9 Jan holds day 3
    assert np.isclose(mean.sel(dayofyear=1), 1 / 7)  # week 1-7 Jan holds day 3
    assert np.isclose(mean.sel(dayofyear=4), 0.0)  # week 4-10 Jan does not
    total = weekly_from_6h(da * 0.001, "sum").squeeze()  # 1 mm per 6 h for one day = 4 mm
    assert np.isclose(total.sel(dayofyear=3), 4.0)

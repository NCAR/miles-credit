import pandas as pd

from aiwq.threshold_lag import best_lags


def test_best_lags_picks_min_rms_and_hemispheric_crossing():
    lags = list(range(-3, 4))
    table = pd.DataFrame(
        {
            "variable": "tas",
            "lag": lags,
            "nh": [2.0 - 0.5 * lag for lag in lags],  # NH offset falls with lag
            "sh": [-1.0 + 0.5 * lag for lag in lags],  # SH offset rises; they meet at lag +3
            "rms": [abs(lag - 1) + 1.0 for lag in lags],
        }
    )
    best = best_lags(table)["tas"]
    assert best["min_rms"] == 1
    assert best["nh_equals_sh"] == 3

"""AIWQ products: week dates, MSLP, weekly windows (new and live), quintile probabilities, regrid."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from aiwq.products import (
    GRAVITY,
    LAPSE_RATE,
    RD,
    _live_member,
    mslp_cam,
    product_name,
    quintile_probabilities,
    threshold_date,
    week_start,
    weekly_from_ensemble,
)

INIT = "2026-10-22"  # a Thursday


def test_week_dates_and_names():
    assert week_start(INIT, 1) == pd.Timestamp("2026-10-26")
    assert week_start(INIT, 3) == pd.Timestamp("2026-11-09")
    assert week_start(INIT, 4) == pd.Timestamp("2026-11-16")
    assert week_start("2026-10-26", 1) == pd.Timestamp("2026-11-02")  # an init on a Monday starts a week later
    assert product_name("pr", INIT, 3) == "pr_init20261022_forecast20261109-20261115.nc"


def test_threshold_date():
    times = pd.date_range("2025-08-01", "2026-12-31", freq="D")  # the thresholds file
    assert threshold_date(times, "2026-12-28") == pd.Timestamp("2026-12-28")
    assert threshold_date(times, "2027-01-04") == pd.Timestamp("2026-01-04")  # same calendar day, nearest year
    assert threshold_date(times, "2027-11-15") == pd.Timestamp("2026-11-15")
    assert threshold_date(times, "2028-02-29") == pd.Timestamp("2026-02-28")
    assert threshold_date(times, "2025-03-02") == pd.Timestamp("2026-03-02")  # before the file starts
    assert threshold_date(times, "2024-10-07") == pd.Timestamp("2025-10-07")
    with pytest.raises(ValueError):
        threshold_date(pd.date_range("2026-01-01", "2026-01-31"), "2027-02-01")


def test_mslp_cam():
    ps, t, p_lev = np.array([1.0e5]), np.array([280.0]), np.array([9.8e4])
    np.testing.assert_allclose(mslp_cam(ps, t, p_lev, np.array([0.0])), 1.0e5)  # sea level: PS
    phis = np.array([2000.0 * GRAVITY])
    ps, p_lev = np.array([8.0e4]), np.array([7.8e4])
    out = mslp_cam(ps, t, p_lev, phis)
    alpha = LAPSE_RATE * RD / GRAVITY
    ts = 280.0 + alpha * 280.0 * (8.0e4 / 7.8e4 - 1.0)  # below 290.5 with a sea-level value above: case 1
    gamma = GRAVITY / phis[0] * (290.5 - ts)
    beta, x = phis[0] / (RD * ts), gamma * phis[0] / (GRAVITY * ts)
    np.testing.assert_allclose(out, 8.0e4 * np.exp(beta * (1 - x / 2 + x**2 / 3)), rtol=1e-12)


def test_quintile_probabilities():
    lat, lon = [0.0], [0.0]
    cut = xr.DataArray(
        [[[1.0]], [[2.0]], [[3.0]], [[4.0]]],
        dims=["quantile", "latitude", "longitude"],
        coords={"quantile": [0.2, 0.4, 0.6, 0.8], "latitude": lat, "longitude": lon},
    )
    field = xr.DataArray(
        np.array([0.5, 1.0, 2.5, 2.9, 4.0, 9.0, 3.5, 0.0])[:, None, None],
        dims=["member", "latitude", "longitude"],
        coords={"latitude": lat, "longitude": lon},
    )
    probs = quintile_probabilities(field, cut)
    np.testing.assert_allclose(probs.values[:, 0, 0], [2 / 8, 1 / 8, 2 / 8, 1 / 8, 2 / 8])
    assert list(probs["quintile"].values) == [0.2, 0.4, 0.6, 0.8, 1.0]


def test_weekly_from_ensemble_uses_monday_to_sunday_days():
    days = pd.date_range(INIT, periods=32, freq="D")
    shape = (2, 32, 1, 2)
    ens = xr.Dataset(
        {
            "TREFHT_daily": (
                ("member", "day", "latitude", "longitude"),
                np.broadcast_to(np.arange(32.0)[None, :, None, None], shape).copy(),
            ),
            "PRECT_daily": (("member", "day", "latitude", "longitude"), np.full(shape, 0.001)),
            "PS_daily": (("member", "day", "latitude", "longitude"), np.full(shape, 1.0e5)),
            "T_bottom_daily": (("member", "day", "latitude", "longitude"), np.full(shape, 280.0)),
        },
        coords={"member": [1, 2], "day": days, "latitude": [0.0], "longitude": [0.0, 1.0]},
    )
    statics = xr.Dataset(
        {
            "PHIS": (("latitude", "longitude"), np.zeros((1, 2))),
            "hyai": ("ilev", np.zeros(33)),
            "hybi": ("ilev", np.linspace(0, 1, 33)),
        },
        coords={"latitude": [0.0], "longitude": [0.0, 1.0]},
    )
    out = weekly_from_ensemble(ens, INIT, 3, statics)
    np.testing.assert_allclose(out["tas"].values, np.mean(np.arange(18, 25)))  # days 18-24 = 9-15 Nov
    np.testing.assert_allclose(out["pr"].values, 0.001 * 4 * 7 * 1000)  # 28 accumulations, mm
    np.testing.assert_allclose(out["mslp"].values, 1.0e5)  # sea level
    with pytest.raises(ValueError, match="needs 7 days"):
        weekly_from_ensemble(ens, INIT, 5, statics)


def test_live_windows_reproduce_prepare_forecast(tmp_path):
    init = pd.Timestamp(INIT)
    for hour in range(6, 32 * 24 + 1, 6):
        t = init + pd.Timedelta(hours=hour)
        xr.Dataset(
            {
                "TREFHT": (("time", "latitude", "longitude"), np.full((1, 1, 1), float(hour), np.float32)),
                "PRECT": (("time", "latitude", "longitude"), np.full((1, 1, 1), 1e-3, np.float32)),
                "mean_sea_level_pressure": (("time", "latitude", "longitude"), np.full((1, 1, 1), 1.0e5)),
            },
            coords={"time": [t], "latitude": [0.0], "longitude": [0.0]},
        ).to_netcdf(tmp_path / f"pred_001_2026-10-22T00Z_{hour:03d}.nc")
    out = _live_member(1, tmp_path, INIT, [3, 4])
    # week 3 in the live code: tas over 9 Nov 00Z .. 15 Nov 18Z (28 steps), pr over 9 Nov 00Z .. 16 Nov 12Z (31 steps)
    np.testing.assert_allclose(out[3]["tas"].values, np.mean(np.arange(18 * 24, 24 * 24 + 19, 6)))
    np.testing.assert_allclose(out[3]["pr"].values, 31 * 1e-3 * 1000, rtol=1e-6)
    np.testing.assert_allclose(out[4]["pr"].values, 29 * 1e-3 * 1000, rtol=1e-6)  # truncated at the last step


def test_regrid_to_aiwq_grid():
    pytest.importorskip("xesmf")
    from aiwq.products import regrid_to_aiwq

    lat, lon = np.linspace(-90, 90, 192), np.arange(288) * 1.25
    da = xr.DataArray(
        np.ones((5, 192, 288)), dims=["quintile", "latitude", "longitude"], coords={"latitude": lat, "longitude": lon}
    )
    out = regrid_to_aiwq(da)
    assert out.shape == (5, 121, 240)
    np.testing.assert_allclose(out.values, 1.0)

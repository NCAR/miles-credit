"""RPSS scoring with the AIWQ package's own functions on synthetic 1.5 degree fields."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

pytest.importorskip("AI_WQ_package.forecast_evaluation")

from aiwq.products import week_start  # noqa: E402
from aiwq.score import on_grid, rpss, score  # noqa: E402
from scripts_fetch import week_mondays  # noqa: E402

LAT_N2S = np.arange(90, -91.5, -1.5)  # observation files run north to south
LON = np.arange(0, 360, 1.5)


def _obs_world(value):
    return xr.DataArray(
        np.full((LAT_N2S.size, LON.size), value),
        dims=["latitude", "longitude"],
        coords={"latitude": LAT_N2S, "longitude": LON},
    )


def _clim():
    return xr.DataArray(
        np.broadcast_to(np.array([1.0, 2.0, 3.0, 4.0])[:, None, None], (4, LAT_N2S.size, LON.size)).copy(),
        dims=["quantile", "latitude", "longitude"],
        coords={"quantile": [0.2, 0.4, 0.6, 0.8], "latitude": LAT_N2S, "longitude": LON},
    )


def _forecast(probs):
    lat = LAT_N2S[::-1]  # products run south to north
    return xr.DataArray(
        np.broadcast_to(np.asarray(probs)[:, None, None], (5, lat.size, LON.size)).copy(),
        dims=["quintile", "latitude", "longitude"],
        coords={"quintile": [0.2, 0.4, 0.6, 0.8, 1.0], "latitude": lat, "longitude": LON},
    )


def test_perfect_and_climatological_forecasts():
    obs, clim, lsm = _obs_world(2.5), _clim(), _obs_world(1.0)  # 2.5 falls in the middle quintile
    assert rpss(_forecast([0, 0, 1, 0, 0]), obs, clim, "mslp", lsm) == pytest.approx(1.0)
    assert rpss(_forecast([0.2] * 5), obs, clim, "mslp", lsm) == pytest.approx(0.0)
    assert rpss(_forecast([1, 0, 0, 0, 0]), obs, clim, "tas", lsm) < 0


def test_on_grid_handles_latitude_order():
    fc = _forecast([0.1, 0.2, 0.3, 0.2, 0.2])
    fc[:, 0, 0] = 9.0  # south pole, first longitude
    out = on_grid(fc, _obs_world(0.0))
    assert float(out.sel(latitude=-90.0, longitude=0.0)[0]) == 9.0
    assert list(out["latitude"].values[:2]) == [90.0, 88.5]


def test_week_mondays_match_products():
    for week in (1, 2, 3, 4):
        assert pd.Timestamp(week_mondays("2026-10-22", [week])[0]) == week_start("2026-10-22", week)


def test_score_table(tmp_path):
    monday = week_start("2026-10-22", 3)
    obs_dir, prod = tmp_path / "obs", tmp_path / "prod"
    obs_dir.mkdir(), prod.mkdir()
    lsm = _obs_world(1.0).expand_dims(time=[0])
    lsm.rename("lsm").to_netcdf(obs_dir / "land_sea_mask_1pt5DEG.nc")
    for v in ("tas", "pr", "mslp"):
        name = {"pr": "WEEKLYSUM"}.get(v, "WEEKLYMEAN")
        _obs_world(2.5).rename(v).to_dataset().to_netcdf(obs_dir / f"{v}_obs_{name}_{monday:%Y%m%d}.nc")
        _clim().rename(v).to_netcdf(obs_dir / f"{v}_20yrCLIM_{name}_quintiles_{monday:%Y%m%d}.nc")
        _forecast([0, 0, 1, 0, 0]).rename(v).to_netcdf(
            prod / f"{v}_init20261022_forecast{monday:%Y%m%d}-{monday + pd.Timedelta(days=6):%Y%m%d}.nc"
        )
    table = score({"perfect": str(prod)}, obs_dir, "2026-10-22", weeks=[3])
    np.testing.assert_allclose(table["perfect"].values, 1.0)

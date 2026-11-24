"""End-to-end IC build on synthetic GEFS tiles: species, clip, terrain adjustment, output layout."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from aiwq.ics import OUTPUT_VARIABLES, build_member_ic, clip_qtot

INIT = pd.Timestamp("2026-10-22T00")
SPECIES = {"sphum": 4e-3, "rainwat": 1e-4, "snowwat": 2e-4, "graupel": 3e-4, "liq_wat": 1e-2, "ice_wat": 1e-2}
N_LEV, N_LAT, N_LON = 4, 2, 2


@pytest.fixture
def case(tmp_path):
    member_dir = tmp_path / "gefs" / INIT.strftime("gefs.%Y%m%d/%H") / "c00"
    member_dir.mkdir(parents=True)
    gefs_a = np.array([0.0, 5000.0, 10000.0, 5000.0, 0.0])
    gefs_b = np.array([0.0, 0.0, 0.2, 0.6, 1.0])
    xr.Dataset({"vcoord": (("nvcoord", "levsp"), np.stack([gefs_a, gefs_b]))}).to_netcdf(member_dir / "gfs_ctrl.nc")
    shape3, shape2 = (N_LEV, N_LAT, N_LON), (N_LAT, N_LON)
    coords = {
        "geolat": (("lat", "lon"), np.zeros(shape2)),
        "geolon": (("lat", "lon"), np.zeros(shape2)),
        "lat": np.arange(N_LAT),
        "lon": np.arange(N_LON),
        "lev": np.arange(N_LEV),
        "levp": np.arange(N_LEV + 1),
        "latp": np.arange(N_LAT + 1),
        "lonp": np.arange(N_LON + 1),
    }
    for tile in range(1, 7):
        atm = {name: (("lev", "lat", "lon"), np.full(shape3, value)) for name, value in SPECIES.items()}
        atm["t"] = (
            ("lev", "lat", "lon"),
            np.broadcast_to(np.linspace(220.0, 288.0, N_LEV)[:, None, None], shape3).copy(),
        )
        atm["ps"] = (("lat", "lon"), np.full(shape2, 95000.0))
        atm["u_s"] = (("lev", "latp", "lon"), np.full((N_LEV, N_LAT + 1, N_LON), 10.0))
        atm["v_w"] = (("lev", "lat", "lonp"), np.full((N_LEV, N_LAT, N_LON + 1), -4.0))
        zh = np.array([20000.0, 12000.0, 6000.0, 2000.0, 500.0])
        atm["zh"] = (("levp", "lat", "lon"), np.broadcast_to(zh[:, None, None], (N_LEV + 1, *shape2)).copy())
        xr.Dataset(atm, coords=coords).to_netcdf(member_dir / f"gfs_data.tile{tile}.nc")
        sfc = {
            name: (("Time", "yaxis_1", "xaxis_1"), np.full((1, *shape2), value))
            for name, value in {"t2m": 287.0, "tsea": 250.0, "tref": 272.0, "fice": 0.6, "slmsk": 2.0}.items()
        }
        xr.Dataset(sfc, coords={"Time": [1]}).to_netcdf(member_dir / f"sfc_data.tile{tile}.nc")
    per_tile = N_LAT * N_LON
    lat, lon = np.array([-45.0, 45.0]), np.array([0.0, 120.0, 240.0])
    xr.Dataset(
        {
            "S": ("n_s", np.full(6 * per_tile, 1.0 / per_tile)),
            "row": ("n_s", np.repeat(np.arange(6), per_tile) + 1),
            "col": ("n_s", np.arange(6 * per_tile) + 1),
            "dst_grid_dims": ("dst_grid_rank", np.array([lon.size, lat.size])),
            "xc_b": ("n_b", np.tile(lon, lat.size)),
            "yc_b": ("n_b", np.repeat(lat, lon.size)),
            "xc_a": ("n_a", np.zeros(6 * per_tile)),
        }
    ).to_netcdf(tmp_path / "weights.nc")
    xr.Dataset(
        {
            "PHIS": (("latitude", "longitude"), np.zeros((2, 3))),
            "hyai": ("ilev", [0.0, 2000.0, 500.0, 0.0]),
            "hybi": ("ilev", [0.0, 0.1, 0.9, 1.0]),
        },
        coords={"latitude": lat, "longitude": lon, "level": [100.0, 600.0, 950.0]},
    ).to_netcdf(tmp_path / "statics.nc")
    return tmp_path


def test_build_member_ic(case):
    total = SPECIES["sphum"] + SPECIES["rainwat"] + SPECIES["snowwat"] + SPECIES["graupel"]
    qtot_max = np.array([1.0, 1.0, 0.0045])  # clips the bottom level only
    ds = build_member_ic("c00", INIT, str(case / "gefs"), str(case / "weights.nc"), str(case / "statics.nc"), qtot_max)

    assert list(ds.data_vars) == OUTPUT_VARIABLES
    assert all(ds[v].dtype == np.float32 for v in ds.data_vars)
    assert ds["time"].values[0] == np.datetime64(INIT)
    np.testing.assert_allclose(ds["level"].values, [100.0, 600.0, 950.0])
    # vapour + rain + snow + graupel; cloud liquid and ice are left out
    np.testing.assert_allclose(ds["Qtot"].values[0, :2], total, rtol=1e-6)
    np.testing.assert_allclose(ds["Qtot"].values[0, 2], 0.0045, rtol=1e-6)
    assert list(ds["Qtot"].attrs["clipped_points_per_level"]) == [0, 0, 6]
    # CAM terrain (0 m) is 500 m below GEFS terrain, so surface pressure rises
    assert (ds["PS"].values > 95000.0).all()
    np.testing.assert_allclose(ds["U"].values, 10.0, rtol=1e-6)
    np.testing.assert_allclose(ds["V"].values, -4.0, rtol=1e-6)
    np.testing.assert_allclose(ds["tref"].values, 272.0)
    np.testing.assert_allclose(ds["ICEFRAC"].values, 0.6, rtol=1e-6)


def test_clip_qtot_counts_negative_and_high_points():
    q = xr.DataArray(np.array([[[-1e-4, 2e-3], [5e-3, 1e-3]]]), dims=["level", "latitude", "longitude"])
    clipped, changed = clip_qtot(q, [4e-3])
    np.testing.assert_allclose(clipped.values, [[[0.0, 2e-3], [4e-3, 1e-3]]])
    assert int(changed[0]) == 2

"""Forcing: neighbour fill, SST conventions, noleap date matching and the full build."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from aiwq.forcing import build_forcing, cesm_at, fill_from_neighbours, ocean_sst


def test_fill_reaches_inner_points_and_wraps_longitude():
    field = np.array([[1.0, 1.0, 1.0, 5.0], [np.nan, np.nan, 1.0, 5.0]])
    targets = np.isnan(field)
    out, left = fill_from_neighbours(field, targets)
    assert left == 0
    # (1, 0) touches (0, 0), (0, 1), (1, 1)-target and, across the date line, (0, 3) and (1, 3)
    np.testing.assert_allclose(out[1, 0], np.mean([1.0, 1.0, 5.0, 5.0]))
    assert np.isfinite(out[1, 1])


def test_ocean_sst_conventions():
    tref = np.array([[300.0, 320.0, 240.0, 271.0], [300.0, 300.0, 250.0, 280.0]])
    landfrac = np.array([[0.0, 0.6, 1.8, 0.0], [0.0, 0.0, 1.7, 1.0]])
    icefrac = np.array([[0.0, 0.0, 0.9, 0.0], [0.0, 0.0, 0.8, 0.0]])
    cesm_land = np.zeros((2, 4), bool)
    cesm_land[1, 3] = True
    sst, n_filled = ocean_sst(tref, landfrac, icefrac, cesm_land)
    assert n_filled == 1  # the hot coastal cell (0, 1)
    # neighbours: open water 300, 300, 300 and two ice cells, which count as 273 K
    np.testing.assert_allclose(sst[0, 1], np.mean([300.0, 273.0, 300.0, 300.0, 273.0]))
    assert sst[0, 2] == 273.0 and sst[1, 2] == 273.0  # ice-surface temperatures floored
    assert sst[0, 3] == 273.0  # sub-freezing open water floored
    assert sst[1, 3] == 283.0  # land fill


def _noleap_file(path, start, periods):
    times = xr.date_range(start, periods=periods, freq="6h", calendar="noleap", use_cftime=True)
    shape = (periods, 2, 3)
    solin = np.broadcast_to((np.arange(periods) * 1.0)[:, None, None], shape).copy()
    sst = np.full(shape, 290.0)
    sst[:, 0, 0] = 283.0
    xr.Dataset(
        {
            "SOLIN": (("time", "latitude", "longitude"), solin),
            "co2vmr_3d": (("time", "latitude", "longitude"), np.full(shape, 4.3e-4)),
            "SST": (("time", "latitude", "longitude"), sst),
        },
        coords={"time": times, "latitude": [-45.0, 45.0], "longitude": [0.0, 120.0, 240.0]},
    ).to_netcdf(path)


def test_cesm_at_maps_feb_29_to_feb_28(tmp_path):
    _noleap_file(tmp_path / "cesm_2028.nc", "2028-02-28", 12)  # noleap: 28 Feb 00Z .. 2 Mar 18Z
    times = pd.date_range("2028-02-28T18", periods=6, freq="6h")  # 28 Feb 18Z, 29 Feb 00-18Z, 1 Mar 00Z
    out = cesm_at(times, str(tmp_path / "cesm_{year}.nc"), ("SOLIN",))["SOLIN"][:, 0, 0]
    # noleap index: 28 Feb 18Z = 3, 1 Mar 00Z = 4; 29 Feb takes 28 Feb's hours 0, 1, 2, 3
    np.testing.assert_array_equal(out, [3, 0, 1, 2, 3, 4])


def test_build_forcing(tmp_path):
    _noleap_file(tmp_path / "cesm_2026.nc", "2026-10-22", 8)
    xr.Dataset(
        {
            "tref": (("time", "latitude", "longitude"), np.array([[[300.0, 250.0, 301.0], [299.0, 300.0, 302.0]]])),
            "LANDFRAC": (("time", "latitude", "longitude"), np.zeros((1, 2, 3))),
            "ICEFRAC": (("time", "latitude", "longitude"), np.array([[[0.5, 0.95, 0.0], [0.0, 0.0, 1.2]]])),
        },
        coords={"time": [pd.Timestamp("2026-10-22")], "latitude": [-45.0, 45.0], "longitude": [0.0, 120.0, 240.0]},
    ).to_netcdf(tmp_path / "ic.nc")
    ds = build_forcing("2026-10-22", tmp_path / "ic.nc", str(tmp_path / "cesm_{year}.nc"), steps=4)
    assert ds.sizes["time"] == 4 and ds["SST"].dtype == np.float32
    np.testing.assert_array_equal(ds["SOLIN"].values[:, 1, 1], [0, 1, 2, 3])
    assert (ds["SST"].values == ds["SST"].values[0]).all()  # held fixed
    assert ds["SST"].values[0, 0, 0] == 283.0 and ds["ICEFRAC"].values[0, 0, 0] == 0.0  # CESM land
    assert ds["SST"].values[0, 0, 1] == 273.0  # under ice
    assert ds["ICEFRAC"].values[0, 1, 2] == 1.0  # clipped


def test_grid_mismatch_is_an_error(tmp_path):
    _noleap_file(tmp_path / "cesm_2026.nc", "2026-10-22", 4)
    xr.Dataset(
        {v: (("time", "latitude", "longitude"), np.zeros((1, 2, 3))) for v in ("tref", "LANDFRAC", "ICEFRAC")},
        coords={"time": [pd.Timestamp("2026-10-22")], "latitude": [45.0, -45.0], "longitude": [0.0, 120.0, 240.0]},
    ).to_netcdf(tmp_path / "ic.nc")
    with pytest.raises(ValueError, match="grid"):
        build_forcing("2026-10-22", tmp_path / "ic.nc", str(tmp_path / "cesm_{year}.nc"), steps=2)

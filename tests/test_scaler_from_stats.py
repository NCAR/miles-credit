"""``credit preprocess --from-stats``: build scaler JSONs from gen1-style mean/std NetCDF files.

The statistics files mimic a gen1 model's (e.g. the Hugging Face CAMulator's): one value per
level for 3-D variables (on more levels than the config uses), a single value for most 2-D
variables, and one value per gridpoint for surface pressure.
"""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch
import xarray as xr
import yaml
from bridgescaler import load_scaler_dict

from credit.applications.preprocess import write_scalers_from_stats
from credit.preblock import build_preblocks
from credit.preblock.scaler import BridgeScalerTransform, scaler_dict_from_stats

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SRC = "CESM"
FILE_LEVELS = [100.0, 200.0, 300.0, 400.0]  # levels in the statistics files
LEVELS = [200.0, 400.0]  # levels the config uses
NLAT, NLON = 4, 6

T = f"{SRC}/prognostic/3d/T"
PS = f"{SRC}/prognostic/2d/PS"
TREFHT = f"{SRC}/prognostic/2d/TREFHT"
PRECT = f"{SRC}/diagnostic/2d/PRECT"
SOLIN = f"{SRC}/dynamic_forcing/2d/SOLIN"


def _write_stats(tmp_path):
    """Write mean/std files; every value is distinct so a wrong selection shows up."""
    lev = {"level": FILE_LEVELS}
    mean = xr.Dataset(
        {
            "T": ("level", np.array([210.0, 230.0, 250.0, 270.0])),
            "PS": (("latitude", "longitude"), 9.0e4 + np.arange(NLAT * NLON, dtype=float).reshape(NLAT, NLON)),
            "TREFHT": ((), 288.0),
            "PRECT": ((), 3.0e-8),
            "SOLIN": ((), 340.0),
        },
        coords=lev,
    )
    std = xr.Dataset(
        {
            "T": ("level", np.array([5.0, 6.0, 7.0, 8.0])),
            "PS": (("latitude", "longitude"), 500.0 + np.arange(NLAT * NLON, dtype=float).reshape(NLAT, NLON)),
            "TREFHT": ((), 15.0),
            "PRECT": ((), 6.0e-8),
            "SOLIN": ((), 120.0),
        },
        coords=lev,
    )
    mean_path, std_path = tmp_path / "mean.nc", tmp_path / "std.nc"
    mean.to_netcdf(mean_path)
    std.to_netcdf(std_path)
    return str(mean_path), str(std_path)


def _conf(tmp_path, **scaler_args):
    args = {
        "scaler_path": str(tmp_path / "scaler.json"),
        "variables": [],
        "spatial_variables": [PS],
        **scaler_args,
    }
    return {
        "save_loc": str(tmp_path / "run"),
        "data": {
            "source": {
                SRC: {
                    "dataset_type": "local",
                    "level_coord": "level",
                    "levels": LEVELS,
                    "variables": {
                        "prognostic": {"vars_3D": ["T"], "vars_2D": ["PS", "TREFHT"]},
                        "diagnostic": {"vars_2D": ["PRECT"]},
                        "dynamic_forcing": {"vars_2D": ["SOLIN"]},
                        "static": None,
                    },
                }
            },
            "timestep": "6h",
            "forecast_len": 1,
        },
        "trainer": {"mode": "none"},
        "preblocks": {"per_step": {"scaler": {"type": "bridgescaler_transform", "args": args}}},
    }


def _scaler_block(conf):
    return build_preblocks(conf)["scaler"]


def test_layout_and_values(tmp_path):
    mean_path, std_path = _write_stats(tmp_path)
    conf = _conf(tmp_path)
    scaler = scaler_dict_from_stats(conf, _scaler_block(conf), mean_path, std_path)

    # Inputs are prognostic + dynamic forcing, targets prognostic + diagnostic, as in a fitted file.
    assert set(scaler["input"][SRC]) == {T, PS, TREFHT, SOLIN}
    assert set(scaler["target"][SRC]) == {T, PS, TREFHT, PRECT}

    t = scaler["target"][SRC][T]
    np.testing.assert_allclose(t.mean_x_.numpy(), [230.0, 270.0])  # levels 200 and 400 selected
    np.testing.assert_allclose(t.var_x_.numpy(), [36.0, 64.0])
    assert list(t.x_columns_) == [0, 1]
    assert t.channels_last is False

    ps = scaler["input"][SRC][PS]
    assert ps.mean_x_.shape == (NLAT * NLON,)
    np.testing.assert_allclose(ps.mean_x_.numpy(), 9.0e4 + np.arange(NLAT * NLON), rtol=1e-7)

    np.testing.assert_allclose(scaler["target"][SRC][PRECT].var_x_.numpy(), [3.6e-15], rtol=1e-6)


def test_saved_scaler_transforms_like_mean_std(tmp_path):
    """Round trip through the JSON and BridgeScalerTransform: per-level and per-gridpoint z-scores."""
    from bridgescaler import save_scaler_dict

    mean_path, std_path = _write_stats(tmp_path)
    conf = _conf(tmp_path)
    scaler_path = str(tmp_path / "scaler.json")
    save_scaler_dict(scaler_dict_from_stats(conf, _scaler_block(conf), mean_path, std_path), scaler_path)
    block = BridgeScalerTransform(scaler_path=scaler_path, variables=[], spatial_variables=[PS])

    torch.manual_seed(0)
    t = 250 + 10 * torch.randn(2, len(LEVELS), 1, NLAT, NLON)
    ps = 9.0e4 + 500 * torch.randn(2, 1, 1, NLAT, NLON)
    batch = {"input": {SRC: {T: t, PS: ps}}, "target": {SRC: {T: t.clone(), PS: ps.clone()}}}
    out = block(batch)

    t_mean = torch.tensor([230.0, 270.0]).view(1, -1, 1, 1, 1)
    t_std = torch.tensor([6.0, 8.0]).view(1, -1, 1, 1, 1)
    torch.testing.assert_close(out["input"][SRC][T], (t - t_mean) / t_std, rtol=1e-5, atol=1e-5)
    ps_mean = (9.0e4 + torch.arange(NLAT * NLON, dtype=torch.float32)).view(1, 1, 1, NLAT, NLON)
    ps_std = (500.0 + torch.arange(NLAT * NLON, dtype=torch.float32)).view(1, 1, 1, NLAT, NLON)
    torch.testing.assert_close(out["target"][SRC][PS], (ps - ps_mean) / ps_std, rtol=1e-4, atol=1e-4)


def test_block_selection_is_respected(tmp_path):
    mean_path, std_path = _write_stats(tmp_path)
    conf = _conf(tmp_path, variables=[f"{SRC}/prognostic"], data_types=["target"])
    scaler = scaler_dict_from_stats(conf, _scaler_block(conf), mean_path, std_path)
    assert set(scaler) == {"target"}
    assert set(scaler["target"][SRC]) == {T, PS, TREFHT}


@pytest.mark.parametrize(
    ("scaler_args", "edit_stats", "error", "match"),
    [
        # gridpoint statistics for a variable scaled with one mean/std
        ({"spatial_variables": []}, None, ValueError, "spatial_variables"),
        # a variable the files don't cover
        ({}, lambda ds: ds.drop_vars("SOLIN"), KeyError, "SOLIN"),
        # 3-D statistics on levels the config can't select
        ({}, lambda ds: ds.assign(T=("lev2", np.ones(3))), ValueError, "levels"),
        # a zero std would divide by zero
        ({}, lambda ds: ds.assign(TREFHT=0.0), ValueError, "not positive"),
    ],
)
def test_errors(tmp_path, scaler_args, edit_stats, error, match):
    mean_path, std_path = _write_stats(tmp_path)
    if edit_stats is not None:
        with xr.open_dataset(std_path) as ds:
            edited = edit_stats(ds.load())
        os.remove(std_path)
        edited.to_netcdf(std_path)
        if match != "not positive":  # keep the mean file consistent with the std file
            with xr.open_dataset(mean_path) as ds:
                edited = edit_stats(ds.load())
            os.remove(mean_path)
            edited.to_netcdf(mean_path)
    conf = _conf(tmp_path, **scaler_args)
    with pytest.raises(error, match=match):
        scaler_dict_from_stats(conf, _scaler_block(conf), mean_path, std_path)


def test_write_backs_up_existing_scaler(tmp_path):
    mean_path, std_path = _write_stats(tmp_path)
    conf = _conf(tmp_path)
    (tmp_path / "scaler.json").write_text("{}")
    assert write_scalers_from_stats(conf, mean_path, std_path) == [str(tmp_path / "scaler.json")]
    assert len(list(tmp_path.glob("scaler_*.json"))) == 1  # the old file, moved aside
    assert set(load_scaler_dict(str(tmp_path / "scaler.json"))["input"][SRC]) == {T, PS, TREFHT, SOLIN}


def test_rejects_non_standard_scaler(tmp_path):
    mean_path, std_path = _write_stats(tmp_path)
    conf = _conf(tmp_path, scaler_type="quantile")
    with pytest.raises(ValueError, match="standard"):
        write_scalers_from_stats(conf, mean_path, std_path)


def test_rejects_scaler_after_unit_change(tmp_path):
    mean_path, std_path = _write_stats(tmp_path)
    conf = _conf(tmp_path)
    conf["preblocks"]["per_step"] = {
        "log": {"type": "log_transform", "args": {"variables": [PRECT]}},
        **conf["preblocks"]["per_step"],
    }
    with pytest.raises(ValueError, match="change units"):
        write_scalers_from_stats(conf, mean_path, std_path)
    assert not (tmp_path / "scaler.json").exists()


def test_cli_end_to_end(tmp_path):
    """The real `credit preprocess --from-stats` command: no data is read, the scaler is written."""
    mean_path, std_path = _write_stats(tmp_path)
    config = tmp_path / "config.yml"
    config.write_text(yaml.safe_dump(_conf(tmp_path)))
    result = subprocess.run(
        [sys.executable, "-m", "credit.cli", "preprocess", "-c", str(config), "--from-stats", mean_path, std_path],
        env={**os.environ, "PYTHONPATH": REPO},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    scaler = load_scaler_dict(str(tmp_path / "scaler.json"))
    np.testing.assert_allclose(scaler["target"][SRC][T].mean_x_.numpy(), [230.0, 270.0])

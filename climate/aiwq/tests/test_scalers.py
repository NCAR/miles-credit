"""The AIWQ scaler builder must reproduce camulator_gen2's epoch-69 scaler and carry epoch 88's diagnostics."""

import numpy as np
import pytest
import xarray as xr

from aiwq.scalers import EP88_DIAGNOSTICS, MODEL_VARIABLES, build_scaler_dict
from camulator_gen2.make_scaler import build_scaler_dict as build_ep69


@pytest.fixture
def stats(tmp_path):
    names = {n for group in MODEL_VARIABLES.values() for names in group.values() for n in names}
    rng = np.random.default_rng(0)
    mean, std = xr.Dataset(), xr.Dataset()
    for n in sorted(names):
        if n in ("U", "V", "T", "Qtot"):
            mean[n], std[n] = ("level", rng.normal(size=32)), ("level", rng.uniform(1, 2, 32))
        elif n == "PS":
            mean[n], std[n] = (
                (("latitude", "longitude"), rng.normal(size=(4, 6))),
                (("latitude", "longitude"), rng.uniform(1, 2, (4, 6))),
            )
        else:
            mean[n], std[n] = rng.normal(), rng.uniform(1, 2)
    mean.to_netcdf(tmp_path / "mean.nc")
    std.to_netcdf(tmp_path / "std.nc")
    return str(tmp_path / "mean.nc"), str(tmp_path / "std.nc")


def _flat(d):
    return {k: (sc.mean_x_.numpy(), sc.var_x_.numpy()) for section in d.values() for k, sc in section["CESM"].items()}


def test_ep69_matches_camulator_gen2(stats):
    ours, theirs = _flat(build_scaler_dict(*stats, MODEL_VARIABLES["ep69"])), _flat(build_ep69(*stats))
    assert ours.keys() == theirs.keys()
    for key in ours:
        np.testing.assert_array_equal(ours[key][0], theirs[key][0])
        np.testing.assert_array_equal(ours[key][1], theirs[key][1])


def test_ep88_has_its_own_diagnostics(stats):
    target = build_scaler_dict(*stats, MODEL_VARIABLES["ep88"])["target"]["CESM"]
    diags = sorted(k.split("/")[-1] for k in target if "/diagnostic/" in k)
    assert diags == sorted(EP88_DIAGNOSTICS)
    assert target["CESM/prognostic/2d/PS"].mean_x_.numel() == 24  # per grid point

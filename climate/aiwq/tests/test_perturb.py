"""RP ensemble bookkeeping, unstaggering and perturbation."""

import numpy as np
import xarray as xr

from aiwq.perturb import load_rp, member_table, perturb_state, rp_numbers, rp_path, unstagger


def test_member_table_matches_live_numbering():
    table = member_table("2026-10-22")
    assert len(table) == 341 and table.index.min() == 1 and table.index.max() == 341
    c00 = table.loc[1:11]
    assert (c00["gefs"] == "c00").all() and c00.loc[1, "weight"] == 0.0 and c00.loc[1, "rp_file"] == 0
    # copies 2/3, 4/5, ... are +/- pairs of the same file
    for even in range(2, 12, 2):
        assert c00.loc[even, "rp_file"] == c00.loc[even + 1, "rp_file"]
        assert c00.loc[even, "weight"] == 0.15 and c00.loc[even + 1, "weight"] == -0.15
    assert table.loc[12, "gefs"] == "p01" and table.loc[341, "gefs"] == "p30"


def test_rp_numbers_reproducible_and_distinct():
    a, b = rp_numbers("2026-10-22", "p05"), rp_numbers("2026-10-22", "p05")
    assert (a == b).all() and len(set(a)) == 5 and a.min() >= 1 and a.max() <= 999
    assert not (rp_numbers("2026-10-29", "p05") == a).all()
    assert rp_path("2026-10-22", 17).endswith("/10/CESM2.cam.i.M10.diff.17.nc")


def test_unstagger():
    us = np.array([[[1.0, 1.0], [3.0, 3.0]]])  # (lev, slat=2, lon=2) -> lat=3
    vs = np.array([[[0.0, 2.0], [4.0, 6.0], [8.0, 10.0]]])  # (lev, lat=3, slon=2)
    u, v = unstagger(us, vs)
    np.testing.assert_allclose(u[0, :, 0], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(v[0, 0], [1.0, 1.0])  # (0+2)/2 and wrap (2+0)/2


def test_load_rp_and_perturb(tmp_path):
    lev, lat, lon = 2, 3, 4
    path = tmp_path / "rp.nc"
    xr.Dataset(
        {
            "US": (("time", "lev", "slat", "lon"), np.ones((1, lev, lat - 1, lon))),
            "VS": (("time", "lev", "lat", "slon"), np.full((1, lev, lat, lon), 2.0)),
            "T": (("time", "lev", "lat", "lon"), np.full((1, lev, lat, lon), 3.0)),
            "Q": (("time", "lev", "lat", "lon"), np.full((1, lev, lat, lon), -0.01)),
            "PS": (("time", "lat", "lon"), np.full((1, lat, lon), 100.0)),
        },
        coords={"lat": [-60.0, 0.0, 60.0]},
    ).to_netcdf(path)
    rp = load_rp(str(path))
    assert rp["U"].shape == (lev, lat, lon) and rp["U"].dtype == np.float32
    state = {
        "U": np.zeros((lev, lat, lon)),
        "V": np.zeros((lev, lat, lon)),
        "T": np.full((lev, lat, lon), 250.0),
        "Qtot": np.full((lev, lat, lon), 1e-3),
        "PS": np.full((lat, lon), 1e5),
        "TREFHT": np.full((lat, lon), 280.0),
    }
    out = perturb_state(state, rp, -0.15, qtot_max=[1.0, 1.0])
    np.testing.assert_allclose(out["U"], -0.15)
    np.testing.assert_allclose(out["T"], 250.0 - 0.45)
    np.testing.assert_allclose(out["Qtot"], 1e-3 + 0.0015)
    np.testing.assert_allclose(out["PS"], 1e5 - 15.0)
    np.testing.assert_allclose(out["TREFHT"], 280.0)  # not perturbed
    clipped = perturb_state(state, rp, 0.15, qtot_max=[1.0, 1.0])
    assert clipped["Qtot"].min() == 0.0  # 1e-3 - 0.0015 < 0
    assert perturb_state(state, rp, 0.0, qtot_max=[1.0, 1.0])["T"] is state["T"]


def test_rollout_helpers():
    import torch

    from aiwq.rollout import parse_members, perturbed_sample, shard

    assert parse_members("1-3,12", range(1, 342)) == [1, 2, 3, 12]
    assert parse_members("all", [3, 1, 2]) == [1, 2, 3]
    assert shard(list(range(1, 11)), 0, 3) == [1, 2, 3, 4] and shard(list(range(1, 11)), 2, 3) == [8, 9, 10]
    L, H, W = 2, 3, 4
    fields = {f"CESM/prognostic/3d/{v}": torch.zeros(L, 1, H, W) for v in ("U", "V", "T", "Qtot")}
    fields.update({f"CESM/prognostic/2d/{v}": torch.full((1, 1, H, W), 1e5) for v in ("PS", "TREFHT")})
    fields["CESM/static/2d/z_norm"] = torch.ones(1, 1, H, W)
    sample = {"input": {"CESM": fields}, "metadata": {"CESM": {"input_datetime": 0}}}
    rp = {k: np.ones((L, H, W), np.float32) for k in ("U", "V", "T", "Qtot")}
    rp["PS"] = np.full((H, W), 100.0, np.float32)
    out = perturbed_sample(sample, rp, 0.15, qtot_max=[1.0, 1.0])
    assert out["input"]["CESM"]["CESM/prognostic/3d/U"].shape == (L, 1, H, W)
    np.testing.assert_allclose(out["input"]["CESM"]["CESM/prognostic/3d/U"].numpy(), 0.15)
    np.testing.assert_allclose(out["input"]["CESM"]["CESM/prognostic/2d/PS"].numpy(), 1e5 + 15.0)
    assert out["input"]["CESM"]["CESM/static/2d/z_norm"] is fields["CESM/static/2d/z_norm"]
    assert perturbed_sample(sample, None, 0.0, [1.0, 1.0]) is sample


def test_forcing_keys_advance_the_valid_time():
    import pandas as pd

    from aiwq.rollout import forcing_keys

    keys = forcing_keys("2026-10-22T00", 4, "6h")
    assert keys == [
        (pd.Timestamp("2026-10-22T06"), 1),
        (pd.Timestamp("2026-10-22T12"), 2),
        (pd.Timestamp("2026-10-22T18"), 3),
    ]

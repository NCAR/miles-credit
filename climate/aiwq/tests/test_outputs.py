"""Accumulator bookkeeping and pressure-level fields on synthetic states."""

import numpy as np
import pandas as pd
import pytest
import torch

from aiwq.outputs import EnsembleAccumulator, pressure_level_fields

RD = 287.06


def _levels(n=16):
    """Pure sigma levels (a = 0), top interface at 1 hPa-ish."""
    b_half = torch.linspace(0.01, 1.0, n + 1, dtype=torch.float64)
    return torch.zeros(n + 1, dtype=torch.float64), b_half


def test_isothermal_column_geopotential_and_interp():
    a_half, b_half = _levels()
    B, L, H, W = 2, 16, 2, 3
    T = torch.full((B, L, H, W), 250.0, dtype=torch.float64)
    Q = torch.zeros_like(T)
    U = torch.linspace(0, 30, L, dtype=torch.float64).view(1, L, 1, 1).expand(B, L, H, W).clone()
    PS = torch.full((B, H, W), 1.0e5, dtype=torch.float64)
    out = pressure_level_fields(T, Q, U, PS, torch.zeros(H, W, dtype=torch.float64), a_half, b_half, [500.0, 850.0])
    # isothermal, dry, PHIS = 0: Z(p) = Rd T ln(ps / p)
    np.testing.assert_allclose(out["Z"][:, 0].numpy(), RD * 250.0 * np.log(2.0), rtol=1e-9)  # exact for isothermal
    np.testing.assert_allclose(out["Z"][:, 1].numpy(), RD * 250.0 * np.log(1e5 / 85000.0), rtol=1e-9)
    np.testing.assert_allclose(out["T"].numpy(), 250.0, rtol=1e-6)
    assert out["U"].shape == (B, 2, H, W)


def _step_output(B, L, H, W, step):
    t2 = lambda v: torch.full((B, 1, 1, H, W), float(v))  # noqa: E731
    return {
        "CESM": {
            "CESM/prognostic/3d/U": torch.full((B, L, 1, H, W), 10.0),
            "CESM/prognostic/3d/T": torch.full((B, L, 1, H, W), 250.0 + step),
            "CESM/prognostic/3d/Qtot": torch.zeros((B, L, 1, H, W)),
            "CESM/prognostic/2d/PS": t2(1e5),
            "CESM/prognostic/2d/TREFHT": t2(280.0 + step),
            "CESM/diagnostic/2d/PRECT": t2(step),
        }
    }


def test_accumulator_six_hourly_daily_and_dataset():
    B, L, H, W, n_steps = 2, 16, 2, 3, 8
    a_half, b_half = _levels(L)
    acc = EnsembleAccumulator(n_steps, torch.zeros(H, W), a_half.float(), b_half.float())
    init = pd.Timestamp("2026-10-22T00")
    for step in range(1, n_steps + 1):
        acc(_step_output(B, L, H, W, step), init, step, 6)
    ds = acc.to_dataset(
        [1, 2], np.arange(H) * 1.0, np.arange(W) * 1.0, member_info={"gefs": ["c00", "c00"]}, attrs={"model": "x"}
    )
    assert ds["TREFHT"].shape == (2, 8, H, W) and ds["PRECT_daily"].shape == (2, 2, H, W)
    np.testing.assert_allclose(ds["PRECT"].values[0, :, 0, 0], np.arange(1, 9))
    np.testing.assert_allclose(ds["PRECT_daily"].values[0, :, 0, 0], [2.5, 6.5])  # mean of steps 1-4, 5-8
    np.testing.assert_allclose(ds["T_bottom"].values[0, :, 0, 0], 250.0 + np.arange(1, 9))
    assert {"Z500_daily", "U200_daily", "U850_daily", "T850_daily"} <= set(ds.data_vars)
    assert pd.Timestamp(ds["time"].values[0]) == pd.Timestamp("2026-10-22T06")
    assert pd.Timestamp(ds["day"].values[1]) == pd.Timestamp("2026-10-23")
    assert list(ds["gefs"].values) == ["c00", "c00"] and ds.attrs["model"] == "x"


def test_accumulator_rejects_nan_and_missing_steps():
    B, L, H, W = 1, 16, 2, 3
    a_half, b_half = _levels(L)
    acc = EnsembleAccumulator(4, torch.zeros(H, W), a_half.float(), b_half.float())
    out = _step_output(B, L, H, W, 1)
    out["CESM"]["CESM/diagnostic/2d/PRECT"][0, 0, 0, 1, 1] = float("nan")
    with pytest.raises(FloatingPointError, match="PRECT"):
        acc(out, pd.Timestamp("2026-10-22"), 1, 6)
    acc2 = EnsembleAccumulator(4, torch.zeros(H, W), a_half.float(), b_half.float())
    acc2(_step_output(B, L, H, W, 1), pd.Timestamp("2026-10-22"), 1, 6)
    with pytest.raises(RuntimeError, match="expected 4 steps"):
        acc2.to_dataset([1], np.arange(H), np.arange(W))


def test_geopotential_below_ground_is_continuous_at_the_surface():
    from aiwq.outputs import geopotential_at_pressure, interface_geopotential

    a_half, b_half = _levels(8)
    T = torch.full((8, 1, 1, 1), 280.0, dtype=torch.float64)
    PS = torch.full((1, 1, 1), 90000.0, dtype=torch.float64)
    PHIS = torch.full((1, 1, 1), 9000.0, dtype=torch.float64)
    phi_half, p_half = interface_geopotential(T, torch.zeros_like(T), PS, PHIS, a_half, b_half)
    at_surface = geopotential_at_pressure(phi_half, p_half, T[-1], PS, PHIS, 90000.0)
    just_below = geopotential_at_pressure(phi_half, p_half, T[-1], PS, PHIS, 90001.0)
    np.testing.assert_allclose(at_surface.numpy(), 9000.0, rtol=1e-9)
    assert just_below.item() < 9000.0 and abs(just_below.item() - 9000.0) < 1.0

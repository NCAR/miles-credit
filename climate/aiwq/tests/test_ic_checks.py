"""check_member: wind ratio, PS z-score bands and Qtot range flags on synthetic fields."""

import numpy as np
import xarray as xr

from aiwq.ic_checks import check_member


def _state(u, ps, q, t=250.0):
    lat, lon = np.array([-30.0, 0.0, 30.0]), np.arange(4) * 90.0
    shape3, shape2 = (2, 3, 4), (3, 4)
    return xr.Dataset(
        {
            "U": (("level", "latitude", "longitude"), np.full(shape3, u)),
            "V": (("level", "latitude", "longitude"), np.full(shape3, u / 2)),
            "T": (("level", "latitude", "longitude"), np.full(shape3, t)),
            "Qtot": (("level", "latitude", "longitude"), np.full(shape3, q)),
            "PS": (("latitude", "longitude"), np.full(shape2, ps)),
        },
        coords={"latitude": lat, "longitude": lon},
    )


def test_check_member():
    mean = xr.Dataset(
        {
            "PS": (("latitude", "longitude"), np.full((3, 4), 1e5)),
            "Qtot": ("level", [1e-3, 1e-3]),
            "T": ("level", [250.0, 250.0]),
        }
    )
    std = xr.Dataset(
        {
            "PS": (("latitude", "longitude"), np.full((3, 4), 1e3)),
            "Qtot": ("level", [1e-3, 1e-3]),
            "T": ("level", [10.0, 10.0]),
        }
    )
    zs = np.zeros((3, 4))
    zs[0] = 1500.0
    stats = check_member(_state(10.0, 1e5 + 2e3, 3e-3), _state(15.0, 1e5, 1e-3), mean, std, zs, qtot_max=[2e-3, 4e-3])
    np.testing.assert_allclose([stats["U_ratio"], stats["V_ratio"]], 2 / 3)
    np.testing.assert_allclose([stats["PS_zrms_0-200m"], stats["PS_zrms_1000-2000m"]], 2.0)
    assert np.isnan(stats["PS_zrms_>2000m"])
    assert stats["Qtot_over_max"] == 12 and stats["Qtot_negative"] == 0
    np.testing.assert_allclose(stats["Qtot_max_z"], 2.0)
    assert stats["T_max_absz"] == 0.0

"""Training ranges: per-level min/max across files, strided in time."""

import numpy as np
import xarray as xr

from aiwq.training_ranges import combine, file_ranges


def _write(path, offset):
    q = np.arange(8 * 2 * 3 * 4, dtype=float).reshape(8, 2, 3, 4) + offset
    q[1] = 1e9  # only on an odd step, which stride 2 skips
    xr.Dataset(
        {
            "Qtot": (("time", "level", "latitude", "longitude"), q),
            "PS": (("time", "latitude", "longitude"), q[:, 0] * 2),
        },
        coords={"level": [10.0, 900.0]},
    ).to_netcdf(path)
    return str(path)


def test_ranges_per_level_and_global_across_files(tmp_path):
    files = [_write(tmp_path / "a.nc", 0.0), _write(tmp_path / "b.nc", 1000.0)]
    results = [file_ranges(f, ["Qtot", "PS"], stride=2) for f in files]
    ds = combine(results, ["Qtot", "PS"], level_values=np.array([10.0, 900.0]))
    # level 0 holds values 0..11 (+24k per step); stride 2 keeps steps 0,2,4,6
    np.testing.assert_allclose(ds["Qtot_min"].values, [0.0, 12.0])
    np.testing.assert_allclose(ds["Qtot_max"].values, [1000.0 + 6 * 24 + 11, 1000.0 + 6 * 24 + 23])
    assert ds["PS_min"].ndim == 0 and ds["Qtot_max"].attrs["n_samples"] == 8
    assert list(ds["level"].values) == [10.0, 900.0]

"""Check new initial conditions against the live pipeline's ICs and the training statistics.

For each GEFS member, compares ``gefs_cam_{member}.nc`` (``aiwq.ics``) with the live pipeline's
``gefs_cam_grid_{member}.nc`` for the same init and reports:

* ``U_ratio``/``V_ratio``: area-weighted RMS(new) / RMS(old). The live unstaggering made winds 1.5x too strong,
  so about 0.667 is expected.
* ``maxU_new``/``maxU_old``: largest wind speed component.
* ``PS_zrms_<band>``: RMS of the PS z-score (training mean/std, per grid point) by CAM surface height band
  (0-200, 200-1000, 1000-2000, >2000 m). About 1 everywhere means PS sits on CAM's terrain.
* ``Qtot_max_z``, ``Qtot_over_max``, ``Qtot_negative``: largest Qtot z-score, points above the per-level
  training maximum, negative points (the last two should be 0).
* ``T_max_absz``: largest |T| z-score.

    python -m aiwq.ic_checks --new-dir .../ics/gefs.20261022/00 --old-dir .../GEFS_CAM/gefs.20261022/00 \\
        --mean .../mean_6h_Coupled_1980_2014_...nc --std .../std_...nc --statics .../statics_...nc \\
        --qtot-range .../training_range_qtot.nc --csv ic_checks.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

BANDS = {
    "0-200m": (-np.inf, 200.0),
    "200-1000m": (200.0, 1000.0),
    "1000-2000m": (1000.0, 2000.0),
    ">2000m": (2000.0, np.inf),
}
GRAVITY = 9.80616


def _weights(lat):
    w = np.cos(np.deg2rad(lat))[:, None]
    return w / w.mean()


def _rms(a, w):
    return float(np.sqrt(np.mean(a**2 * w)))


def check_member(new, old, mean, std, zs, qtot_max):
    """Statistics for one member; ``new``/``old`` are Datasets at one time, ``zs`` is CAM surface height (m)."""
    w = _weights(new["latitude"].values)
    out = {}
    for var in ("U", "V"):
        a, b = new[var].values, old[var].values
        out[f"{var}_ratio"] = _rms(a, w[None]) / _rms(b, w[None])
    out["maxU_new"] = float(np.abs(new["U"].values).max())
    out["maxU_old"] = float(np.abs(old["U"].values).max())
    z_ps = (new["PS"].values - mean["PS"].values) / std["PS"].values
    for band, (lo, hi) in BANDS.items():
        sel = (zs >= lo) & (zs < hi)
        out[f"PS_zrms_{band}"] = float(np.sqrt(np.mean(z_ps[sel] ** 2)))
    q = new["Qtot"].values
    q_mean = mean["Qtot"].values[:, None, None]
    q_std = std["Qtot"].values[:, None, None]
    out["Qtot_max_z"] = float(np.max((q - q_mean) / q_std))
    out["Qtot_over_max"] = int((q > np.asarray(qtot_max)[:, None, None] * (1 + 1e-6)).sum())
    out["Qtot_negative"] = int((q < 0).sum())
    t_z = (new["T"].values - mean["T"].values[:, None, None]) / std["T"].values[:, None, None]
    out["T_max_absz"] = float(np.abs(t_z).max())
    return out


def run(new_dir, old_dir, mean_path, std_path, statics_path, qtot_range_path, members=None):
    """Return a DataFrame with one row per member found in ``new_dir``."""
    with xr.open_dataset(mean_path) as m, xr.open_dataset(std_path) as s:
        mean, std = m.load(), s.load()
    with xr.open_dataset(statics_path) as st:
        zs = st["PHIS"].values / GRAVITY
    with xr.open_dataset(qtot_range_path) as r:
        qtot_max = r["Qtot_max"].values
    rows = {}
    for path in sorted(Path(new_dir).glob("gefs_cam_*.nc")):
        member = path.stem.removeprefix("gefs_cam_")
        if members and member not in members:
            continue
        with xr.open_dataset(path) as n, xr.open_dataset(Path(old_dir) / f"gefs_cam_grid_{member}.nc") as o:
            rows[member] = check_member(n.isel(time=0).load(), o.isel(time=0).load(), mean, std, zs, qtot_max)
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("member")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--new-dir", required=True)
    parser.add_argument("--old-dir", required=True)
    parser.add_argument("--mean", required=True)
    parser.add_argument("--std", required=True)
    parser.add_argument("--statics", required=True)
    parser.add_argument("--qtot-range", required=True)
    parser.add_argument("--csv")
    args = parser.parse_args(argv)
    table = run(args.new_dir, args.old_dir, args.mean, args.std, args.statics, args.qtot_range)
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
        print(table.to_string())
        print("\nacross members (min / median / max):")
        print(table.agg(["min", "median", "max"]).T.to_string())
    if args.csv:
        table.to_csv(args.csv)


if __name__ == "__main__":
    main()

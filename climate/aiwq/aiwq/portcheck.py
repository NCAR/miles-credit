"""Compare a gen2 rollout with what the live AIWQ pipeline saved for the same member and initialization.

The live pipeline saved only ``TREFHT``, ``PRECT`` and ``mean_sea_level_pressure`` per member and step
(``pred_{member}_{init}T00Z_{hour:03d}.nc``, valid time in ``time``). The gen2 rollout saves the model state, and
MSLP is recomputed from it with the live pipeline's own ``interp.py`` (copied unchanged with
``physics_constants.py`` into a package named ``old_credit``), called with the arguments the live ``output.py``
used (config ``predict.interp_pressure``). That keeps the old MSLP quirks (e.g. hyai scaled by P0) on both sides.

    python -m aiwq.portcheck --gen2 .../20261022_0000Z/full.nc --old-dir .../2026-10-22T00Z --member 001 \\
        --statics .../b.e21.CREDIT_climate.statics_1.0deg_32levs_latlon_F32_hyai_fixed.nc \\
        --old-credit-parent .../dir_containing_old_credit --steps 8
"""

import argparse
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

OLD_MSLP = "mean_sea_level_pressure"


def load_old_member(old_dir, member, steps, hours_per_step=6):
    """Concatenate the live pipeline's per-step files for one member (valid times 6 h, 12 h, ...)."""
    files = sorted(Path(old_dir).glob(f"pred_{member}_*_*.nc"))
    by_hour = {int(f.stem.rsplit("_", 1)[1]): f for f in files}
    wanted = [hours_per_step * (i + 1) for i in range(steps)]
    missing = [h for h in wanted if h not in by_hour]
    if missing:
        raise FileNotFoundError(f"No live output for member {member} at hours {missing} in {old_dir}")
    return xr.concat([xr.open_dataset(by_hour[h]).load() for h in wanted], dim="time")


def old_mslp(state, statics_path, old_credit_parent):
    """MSLP from a gen2 state (U, V, T, Qtot on ``level``; PS) with the live pipeline's ``full_state_pressure_interpolation``."""
    if str(old_credit_parent) not in sys.path:
        sys.path.insert(0, str(old_credit_parent))
    interp = importlib.import_module("old_credit.interp")
    with xr.open_dataset(statics_path) as statics:
        phis = statics["PHIS"].values
    out = interp.full_state_pressure_interpolation(
        state[["U", "V", "T", "Qtot", "PS"]].astype("float64"),
        phis,
        pressure_levels=[500.0, 700.0, 850.0],
        interp_fields=["U", "V", "T", "Qtot"],
        q_var="Qtot",
        surface_pressure_var="PS",
        model_level_file=statics_path,
        a_model_name="hyam",
        b_model_name="hybm",
        a_half_name="hyai",
        b_half_name="hybi",
    )
    return out[OLD_MSLP]


def compare_fields(new, old, lat_name="latitude"):
    """Area-weighted difference statistics per time step.

    Args:
        new, old: DataArrays with dims (time, latitude, longitude) on the same grid and times.

    Returns:
        DataFrame indexed by valid time: ``rms_diff``, ``max_abs_diff``, ``old_std`` (area-weighted spatial standard
        deviation of the old field) and ``rel_rms`` = ``rms_diff / old_std``.
    """
    if not np.array_equal(new["time"].values, old["time"].values):
        raise ValueError(f"time mismatch: {new['time'].values} vs {old['time'].values}")
    w = np.cos(np.deg2rad(new[lat_name]))
    w = (w / w.mean()).broadcast_like(new.isel(time=0))
    diff = new - old
    rms = np.sqrt((diff**2 * w).mean(dim=[d for d in diff.dims if d != "time"]))
    mean_old = (old * w).mean(dim=[d for d in old.dims if d != "time"])
    std_old = np.sqrt((((old - mean_old) ** 2) * w).mean(dim=[d for d in old.dims if d != "time"]))
    return pd.DataFrame(
        {
            "rms_diff": rms.values,
            "max_abs_diff": np.abs(diff).max(dim=[d for d in diff.dims if d != "time"]).values,
            "old_std": std_old.values,
            "rel_rms": (rms / std_old).values,
        },
        index=pd.DatetimeIndex(new["time"].values, name="valid_time"),
    )


def run(gen2_path, old_dir, member, statics_path, old_credit_parent, steps):
    """Return a DataFrame of difference statistics for TREFHT, PRECT and MSLP over the first ``steps`` steps."""
    new = xr.open_dataset(gen2_path).isel(time=slice(0, steps)).load()
    old = load_old_member(old_dir, member, steps)
    new_mslp = old_mslp(new, statics_path, old_credit_parent)
    tables = []
    for name, a, b in (
        ("TREFHT", new["TREFHT"], old["TREFHT"]),
        ("PRECT", new["PRECT"], old["PRECT"]),
        ("MSLP", new_mslp, old[OLD_MSLP]),
    ):
        table = compare_fields(a.astype("float64"), b.astype("float64"))
        table.insert(0, "variable", name)
        table.insert(1, "step", np.arange(1, len(table) + 1))
        tables.append(table)
    return pd.concat(tables)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gen2", required=True, help="gen2 rollout file (group_by: full)")
    parser.add_argument("--old-dir", required=True, help="live pipeline output dir for the init")
    parser.add_argument("--member", default="001")
    parser.add_argument("--statics", required=True, help="CAM statics file with PHIS, hyam/hybm/hyai/hybi")
    parser.add_argument("--old-credit-parent", required=True, help="directory holding the old_credit package")
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--csv", help="optional output CSV")
    args = parser.parse_args(argv)
    table = run(args.gen2, args.old_dir, args.member, args.statics, args.old_credit_parent, args.steps)
    with pd.option_context("display.width", 160, "display.float_format", "{:.3e}".format):
        print(table.to_string())
    if args.csv:
        table.to_csv(args.csv)


if __name__ == "__main__":
    main()

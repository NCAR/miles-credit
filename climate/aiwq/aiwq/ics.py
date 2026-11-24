"""Build CAMulator initial conditions from GEFS cold-start tiles, one file per GEFS member.

Uses ``credit.gefs`` (with the ``fix/gefs-cam-init`` fixes) and adds the AIWQ choices:

* ``Qtot = sphum + rainwat + snowwat + graupel``. The training data define ``Qtot = Q + RAINQM + SNOWQM``
  (vapour plus precipitating water, no cloud liquid or cloud ice); graupel is counted with snow.
* Surface pressure is moved from the GEFS terrain to CAM's (``PHIS`` from the statics file), and the
  destination levels are built from it (``credit.gefs.interpolate_vertical_levels``).
* ``Qtot`` is clipped per level to ``[0, training max]`` (``aiwq.training_ranges``). GEFS vapour near the
  tropopause reaches hundreds of training standard deviations.
* The level coordinate is CAM's reference pressure (hPa), as in the training files; data are float32.

Besides the model state (U, V, T, Qtot on 32 levels; PS, TREFHT) each file keeps the GEFS surface fields the
forcing step needs: ``TS`` (``tsea``, skin temperature), ``tref`` (NSST foundation temperature), ``ICEFRAC``
(``fice``) and ``LANDFRAC`` (``slmsk``: 0 sea, 1 land, 2 ice, regridded).

    python -m aiwq.ics --init 2026-10-22 --gefs-root .../AIWQ_init/GEFS --out-dir .../aiwq_gen2/ics \\
        --weights /glade/work/dgagne/camulator_gefs_weights.nc --statics .../statics_..._hyai_fixed.nc \\
        --qtot-range .../training_range_qtot.nc --nprocs 8
"""

import argparse
import importlib.resources
import os
from functools import partial
from multiprocessing import Pool
from os.path import join

import numpy as np
import pandas as pd
import xarray as xr

from credit.gefs import (
    combine_microphysics_terms,
    interpolate_vertical_levels,
    load_member_tiles,
    load_target_surface_geopotential,
    regrid_member,
    rename_variables,
    unstagger_winds,
)

#: Water species summed into Qtot, matching the training definition (Q + RAINQM + SNOWQM).
QTOT_SPECIES = ("sphum", "rainwat", "snowwat", "graupel")
#: GEFS fields read from the tiles.
GEFS_VARIABLES = ["ps", "t", *QTOT_SPECIES, "u_s", "v_w", "zh", "t2m", "tsea", "tref", "fice", "slmsk"]
#: Variables written to each IC file (after renaming to CAM names).
OUTPUT_VARIABLES = ["U", "V", "T", "Qtot", "PS", "TREFHT", "TS", "tref", "ICEFRAC", "LANDFRAC"]
GEFS_MEMBERS = ["c00"] + [f"p{m:02d}" for m in range(1, 31)]


def _metadata_file(name):
    return str(importlib.resources.files("credit.metadata").joinpath(name))


def clip_qtot(qtot, qtot_max):
    """Clip Qtot to ``[0, qtot_max[level]]``; returns the clipped array and the number of points changed per level."""
    upper = xr.DataArray(np.asarray(qtot_max), dims=["level"])
    clipped = qtot.clip(min=0.0).where(qtot.clip(min=0.0) <= upper, upper)
    changed = (clipped != qtot).sum(dim=[d for d in qtot.dims if d != "level"])
    return clipped, changed


def build_member_ic(member, init, gefs_root, weights, statics, qtot_max):
    """Return the CAM-grid initial condition of one GEFS member as an xarray Dataset (float32).

    Args:
        member: GEFS member, e.g. ``c00`` or ``p07``.
        init: initialization time (anything ``pandas.Timestamp`` accepts).
        gefs_root: directory holding ``gefs.YYYYMMDD/HH/<member>/`` cold-start tiles and ``gfs_ctrl.nc``.
        weights: ESMF regrid weights from the GEFS cube sphere to the CAM grid.
        statics: CAM statics file with ``PHIS``, ``hyai``/``hybi`` (``hyai`` in Pa) and the ``level`` coordinate.
        qtot_max: per-level Qtot upper bound (top to bottom, 32 values).
    """
    init_str = pd.Timestamp(init).strftime("%Y-%m-%d %H%M")
    tiles = load_member_tiles(gefs_root, init_str, member, GEFS_VARIABLES)
    tiles = [unstagger_winds(tile) for tile in tiles]
    regrid_ds = regrid_member(tiles, weights)
    regrid_ds = combine_microphysics_terms(regrid_ds, microphysics_vars=QTOT_SPECIES)
    phis = load_target_surface_geopotential(statics, "PHIS", regrid_ds["lat"].values, regrid_ds["lon"].values)
    interp_ds = interpolate_vertical_levels(
        regrid_ds, gefs_root, init_str, member, statics, target_surface_geopotential=phis
    )
    ds = rename_variables(interp_ds, _metadata_file("gefs_to_cam.yml"), _metadata_file("cam.yaml"), init_str)
    ds = ds[OUTPUT_VARIABLES]
    with xr.open_dataset(statics) as st:
        ds = ds.assign_coords(level=st["level"].values)
    ds["Qtot"], changed = clip_qtot(ds["Qtot"], qtot_max)
    ds["Qtot"].attrs["clipped_points_per_level"] = changed.values.astype(np.int64)
    ds["Qtot"].attrs["definition"] = "sphum + rainwat + snowwat + graupel, clipped to [0, training max] per level"
    ds["PS"].attrs["note"] = "GEFS surface pressure moved to CAM PHIS terrain (hypsometric)"
    ds.attrs.update(gefs_member=member, source="GEFS cold-start tiles via aiwq.ics")
    return ds.astype(np.float32)


def write_member_ic(member, init, gefs_root, out_dir, weights, statics, qtot_max):
    """Build one member's IC and write ``{out_dir}/gefs.YYYYMMDD/HH/gefs_cam_{member}.nc``; returns the path."""
    init_ts = pd.Timestamp(init)
    path = join(out_dir, init_ts.strftime("gefs.%Y%m%d/%H"), f"gefs_cam_{member}.nc")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ds = build_member_ic(member, init_ts, gefs_root, weights, statics, qtot_max)
    encoding = {v: {"zlib": True, "complevel": 1} for v in ds.data_vars}
    ds.to_netcdf(path, encoding=encoding)
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", required=True, help="initialization time, e.g. 2026-10-22 or 2026-10-22T00")
    parser.add_argument("--gefs-root", required=True, help="directory with gefs.YYYYMMDD/HH/<member>/ tiles")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--weights", required=True, help="ESMF regrid weights GEFS -> CAM grid")
    parser.add_argument("--statics", required=True, help="CAM statics with PHIS, hyai/hybi and level")
    parser.add_argument("--qtot-range", required=True, help="aiwq.training_ranges output with Qtot_max")
    parser.add_argument("--members", nargs="+", default=GEFS_MEMBERS)
    parser.add_argument("--nprocs", type=int, default=1)
    args = parser.parse_args(argv)
    with xr.open_dataset(args.qtot_range) as rng:
        qtot_max = rng["Qtot_max"].values
    work = partial(
        write_member_ic,
        init=args.init,
        gefs_root=args.gefs_root,
        out_dir=args.out_dir,
        weights=args.weights,
        statics=args.statics,
        qtot_max=qtot_max,
    )
    with Pool(args.nprocs) as pool:
        for path in pool.imap(work, args.members):
            print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()

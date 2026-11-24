"""Per-level min/max of training-data variables, used to keep initial conditions inside what the model has seen.

Reads every ``stride``-th time step of each training file (a stride that is not a multiple of 4 cycles through
the four 6-hourly times of day) and keeps, per variable and level, the minimum and maximum over time and space.
Variables without a level dimension get a single min/max.

    python -m aiwq.training_ranges --files '/glade/campaign/cisl/aiml/credit/cesm_exercise/data/*_Qtot.zarr' \\
        --variables Qtot --stride 29 --workers 16 --out training_range_qtot.nc
"""

import argparse
import glob
from functools import partial
from multiprocessing import Pool

import numpy as np
import xarray as xr


def file_ranges(path, variables, stride, level_dim="level"):
    """Min/max per level (or global) of ``variables`` over every ``stride``-th step of one file."""
    with xr.open_dataset(path, engine="zarr" if path.rstrip("/").endswith(".zarr") else None) as ds:
        out = {}
        for name in variables:
            da = ds[name].isel(time=slice(0, None, stride))
            reduce_dims = [d for d in da.dims if d != level_dim]
            out[name] = (da.min(dim=reduce_dims).values, da.max(dim=reduce_dims).values, int(da.sizes["time"]))
        return out


def combine(results, variables, level_values=None, level_dim="level"):
    """Merge per-file ranges into one Dataset with ``{var}_min``/``{var}_max`` and the sample count."""
    ds = xr.Dataset()
    for name in variables:
        lows = np.stack([r[name][0] for r in results])
        highs = np.stack([r[name][1] for r in results])
        dims = (level_dim,) if lows.ndim == 2 else ()
        ds[f"{name}_min"] = (dims, lows.min(axis=0))
        ds[f"{name}_max"] = (dims, highs.max(axis=0))
        ds[f"{name}_min"].attrs["n_samples"] = ds[f"{name}_max"].attrs["n_samples"] = sum(r[name][2] for r in results)
    if level_values is not None:
        ds = ds.assign_coords({level_dim: level_values})
    return ds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--files", required=True, help="glob of training files (zarr or netCDF)")
    parser.add_argument("--variables", nargs="+", required=True)
    parser.add_argument("--stride", type=int, default=29)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--level-dim", default="level")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    paths = sorted(glob.glob(args.files))
    if not paths:
        raise FileNotFoundError(args.files)
    work = partial(file_ranges, variables=args.variables, stride=args.stride, level_dim=args.level_dim)
    with Pool(args.workers) as pool:
        results = pool.map(work, paths)
    with xr.open_dataset(paths[0], engine="zarr" if paths[0].rstrip("/").endswith(".zarr") else None) as first:
        levels = first[args.level_dim].values if args.level_dim in first.coords else None
    ds = combine(results, args.variables, levels, args.level_dim)
    ds.attrs.update(files=args.files, n_files=len(paths), stride=args.stride)
    ds.to_netcdf(args.out)
    print(f"Wrote {args.out} from {len(paths)} files")
    print(ds)


if __name__ == "__main__":
    main()

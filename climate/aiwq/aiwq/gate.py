"""Compare batched-driver output with single-member stock rollouts of the same realized ICs.

    python -m aiwq.gate --driver .../ensembles/20261022_00/gate/part_000.zarr --stock-dir .../gate/stock \\
        --init 2026-10-22 --members 1 2 3 12
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aiwq.portcheck import compare_fields


def compare(driver_path, stock_dir, init, members):
    """Per member, variable and step: area-weighted relative RMS and max |difference| (driver vs stock)."""
    driver = xr.open_zarr(driver_path)
    stamp = pd.Timestamp(init).strftime("%Y%m%d_%H%MZ")
    tables = []
    for m in members:
        stock = xr.open_dataset(Path(stock_dir) / f"member_{m:03d}" / stamp / "full.nc").load()
        stock["T_bottom"] = stock["T"].isel(level=-1)
        new = driver.sel(member=m).load()
        n = new.sizes["time"]
        for var in ("PS", "TREFHT", "PRECT", "T_bottom"):
            table = compare_fields(new[var].astype("float64"), stock[var].isel(time=slice(0, n)).astype("float64"))
            table.insert(0, "member", m)
            table.insert(1, "variable", var)
            table.insert(2, "step", np.arange(1, n + 1))
            tables.append(table)
    return pd.concat(tables)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--driver", required=True)
    parser.add_argument("--stock-dir", required=True)
    parser.add_argument("--init", required=True)
    parser.add_argument("--members", type=int, nargs="+", required=True)
    parser.add_argument("--csv")
    args = parser.parse_args(argv)
    table = compare(args.driver, args.stock_dir, args.init, args.members)
    with pd.option_context("display.width", 160, "display.max_rows", 500, "display.float_format", "{:.3e}".format):
        print(table.to_string())
        print("\nworst relative RMS per variable:")
        print(table.groupby("variable")["rel_rms"].max().to_string())
    if args.csv:
        table.to_csv(args.csv)


if __name__ == "__main__":
    main()

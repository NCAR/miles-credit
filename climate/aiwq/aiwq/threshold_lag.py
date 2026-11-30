"""Lag scan: CESM threshold medians at shifted dates against the observed climatology.

The threshold check found the CESM thresholds' median 2.3-2.6 K warmer than the observed climatology
over NH land and 0.3-0.6 K cooler over SH land in November. Thresholds labelled a week or two early
would do that, because the NH cools and the SH warms through November. This scan compares the CESM
median at ``monday + lag`` with the observed median for the week starting ``monday``:

* if a mislabelled date is the cause, some lag brings the NH and SH offsets together and shrinks the
  land RMS difference;
* if no lag does, the offset is CESM's own climate (which CAMulator, trained on CESM, shares).

The median is the mean of the 0.4 and 0.6 edges, as in ``aiwq.threshold_check``. tas and pr are land
only, mslp is global, and points whose observed edges are all equal (0 mm deserts) drop out.

    python -m aiwq.threshold_lag --obs-dir $W/obs/20261022 \
        --mondays 2026-10-26 2026-11-02 2026-11-09 2026-11-16 --out-dir $W/threshold_check/20261022
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aiwq.products import THRESHOLDS, VARIABLES, regrid_to_aiwq
from aiwq.score import load_clim, load_land_sea_mask, on_grid
from aiwq.threshold_check import BANDS, band, median, weights, wmean

LAGS = list(range(-21, 22))
UNITS = {"tas": "K", "pr": "mm/week", "mslp": "Pa"}


def scan(obs_dir, mondays, thresholds=THRESHOLDS, lags=LAGS, variables=VARIABLES):
    """One row per variable, Monday and lag: CESM median at monday + lag minus the observed median."""
    lsm = load_land_sea_mask(obs_dir)
    rows = []
    with xr.open_dataset(thresholds) as cut:
        for variable in variables:
            for monday in mondays:
                clim = load_clim(obs_dir, variable, monday)
                qdim = clim.dims[0]
                ref = median(clim)
                w = weights(ref, variable, lsm).where(clim.min(qdim) != clim.max(qdim), 0.0)
                dates = [monday + pd.Timedelta(days=lag) for lag in lags]
                cesm = cut[variable].sel(time=dates, quantile=[0.4, 0.6]).mean("quantile").load()
                cesm = on_grid(regrid_to_aiwq(cesm.transpose("time", "latitude", "longitude")), ref)
                for lag, date in zip(lags, dates, strict=True):
                    diff = cesm.sel(time=date, drop=True) - ref
                    row = {"variable": variable, "monday": monday, "lag": lag, "all": wmean(diff, w)}
                    row.update({k: wmean(diff, band(w, *v)) for k, v in BANDS.items()})
                    row["rms"] = float(np.sqrt(wmean(diff**2, w)))
                    rows.append(row)
    return pd.DataFrame(rows)


def best_lags(mean_table):
    """Per variable: the lag with the smallest RMS difference, and the lag where NH and SH offsets are closest."""
    out = {}
    for variable, g in mean_table.groupby("variable"):
        g = g.set_index("lag")
        out[variable] = {"min_rms": int(g["rms"].idxmin()), "nh_equals_sh": int((g["nh"] - g["sh"]).abs().idxmin())}
    return out


def plot(mean_table, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"nh": "#2a78d6", "tropics": "#eb6834", "sh": "#1baf7a"}
    names = {"nh": "NH > 20°N", "tropics": "tropics", "sh": "SH < 20°S"}
    variables = list(dict.fromkeys(mean_table["variable"]))
    fig, axes = plt.subplots(1, len(variables), figsize=(4.2 * len(variables), 3.6), constrained_layout=True)
    for ax, variable in zip(np.atleast_1d(axes), variables, strict=True):
        g = mean_table[mean_table["variable"] == variable].sort_values("lag")
        ax.axhline(0.0, color="#9a9a9a", lw=0.8)
        ax.axvline(0.0, color="#9a9a9a", lw=0.8, ls=":")
        for key, colour in colours.items():
            ax.plot(g["lag"], g[key], color=colour, lw=2, label=names[key])
            ax.annotate(
                names[key],
                (g["lag"].iloc[-1], g[key].iloc[-1]),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color="#444444",
            )
        ax.set_title(f"{variable} ({UNITS[variable]})", fontsize=10)
        ax.set_xlabel("days added to the CESM threshold date")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_xlim(g["lag"].min(), g["lag"].max() + 9)
    np.atleast_1d(axes)[0].set_ylabel("CESM median − observed median")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("CESM thresholds vs observed climatology at shifted dates (mean of four November weeks)", fontsize=10)
    fig.savefig(path, dpi=150)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--obs-dir", required=True)
    parser.add_argument("--mondays", nargs="+", required=True)
    parser.add_argument("--thresholds", default=THRESHOLDS)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    table = scan(args.obs_dir, [pd.Timestamp(m) for m in args.mondays], args.thresholds)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "threshold_lag.csv", index=False)
    mean = table.groupby(["variable", "lag"], sort=False)[["all", *BANDS, "rms"]].mean().reset_index()
    plot(mean, out / "threshold_lag.png")
    with pd.option_context("display.width", 200, "display.float_format", "{:+.3f}".format):
        for variable, g in mean.groupby("variable", sort=False):
            print(f"\n{variable} ({UNITS[variable]}), mean over {len(args.mondays)} weeks, every 3 days:")
            print(g[g["lag"] % 3 == 0].drop(columns="variable").to_string(index=False))
    print("\nBest lags:", best_lags(mean))


if __name__ == "__main__":
    main()

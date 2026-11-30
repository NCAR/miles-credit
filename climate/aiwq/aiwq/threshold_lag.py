"""Lag scan: weekly climatological medians at shifted dates, CESM thresholds vs observed vs CESM training data.

The threshold check found the CESM thresholds' median 2.3-2.6 K warmer than the observed climatology
over NH land and 0.3-0.6 K cooler over SH land in November. Thresholds labelled a week or two early
would do that, because the NH cools and the SH warms through November. Each scan compares a candidate
median at ``monday + lag`` with a reference median for the week starting ``monday``; a lag that brings
the NH, tropical and SH offsets together and shrinks the land RMS difference is a phase shift between
the two.

Pairs:

* ``cesm-vs-obs``: the CESM thresholds against AIWQ's observed (ERA5) climatology;
* ``training-vs-obs`` (``--training``): CESM's own seasonal cycle, from CAMulator's training data
  (the same CESM2 configuration, ``b.e21.CREDIT_climate_branch_1980``), against the observed climatology;
* ``cesm-vs-training`` (``--training``): the thresholds against their own model's seasonal cycle. If the
  threshold dates are right this is best at lag 0, whatever the model's climate is.

The thresholds' source files (the branch run's yearly zarrs on kjmayer's scratch) are mostly purged, so
the training data stands in for them. Its weekly medians are built the way AI_WQ_package's
``complete_20yr_quintiles`` builds them: daily values, 7-day windows labelled by their first day, then the
0.4 and 0.6 quantiles over 20 years x [-4, -2, 0, 2, 4] days. The median is the mean of those two edges,
as in ``aiwq.threshold_check``. tas and pr are land only, mslp (CESM vs obs only) is global, and points
whose observed edges are all equal (0 mm deserts) drop out.

    python -m aiwq.threshold_lag --obs-dir $W/obs/20261022 --training \
        --mondays 2026-10-26 2026-11-02 2026-11-09 2026-11-16 --out-dir $W/threshold_check/20261022
"""

import argparse
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aiwq.products import THRESHOLDS, VARIABLES, regrid_to_aiwq
from aiwq.score import load_clim, load_land_sea_mask, on_grid
from aiwq.threshold_check import BANDS, band, median, weights, wmean

LAGS = list(range(-21, 22))
UNITS = {"tas": "K", "pr": "mm/week", "mslp": "Pa"}
TRAINING = (
    "/glade/campaign/cisl/aiml/credit/cesm_exercise/data/"
    "b.e21.CREDIT_climate_branch_1980_{year}_zmdata_ERA5scaled_zmdata_Qtot.zarr"
)
TRAINING_YEARS = list(range(1995, 2015))  # the last 20 training years
TRAINING_VARS = {"tas": "TREFHT", "pr": "PRECT"}
WINDOW = (-4, -2, 0, 2, 4)


def cesm_medians(cut, variable, dates):
    """CESM threshold medians at ``dates`` on the AIWQ grid, (time, latitude, longitude)."""
    da = cut[variable].sel(time=list(dates), quantile=[0.4, 0.6]).mean("quantile").load()
    return regrid_to_aiwq(da.transpose("time", "latitude", "longitude"))


def weekly_from_6h(da, how):
    """7-day windows labelled by their first day; day d is the 06-18 UTC steps of d and 00 UTC of d+1.

    ``how`` is "mean" (tas, K) or "sum" (pr, m per 6 h -> mm per week). Returns (dayofyear, lat, lon).
    """
    da = da.assign_coords(time=da.indexes["time"] - datetime.timedelta(hours=6))
    day = da.resample(time="1D")
    daily = day.mean() if how == "mean" else day.sum() * 1000.0
    roll = daily.rolling(time=7)
    weekly = (roll.mean() if how == "mean" else roll.sum()).shift(time=-6)
    return weekly.assign_coords(time=[t.dayofyr for t in weekly.indexes["time"]]).rename(time="dayofyear")


def training_medians(variable, dates, years=TRAINING_YEARS, path=TRAINING):
    """CESM medians from CAMulator's training data at the calendar days of ``dates``, on the AIWQ grid."""
    doys = sorted({pd.Timestamp(d).dayofyear for d in dates})  # 2026 is not a leap year, so doy == noleap doy
    need = sorted({d + o for d in doys for o in WINDOW})
    weekly = []
    for year in years:
        ds = xr.open_zarr(path.format(year=year))
        da = ds[TRAINING_VARS[variable]].sel(time=slice(f"{year}-09-01", f"{year}-12-31")).load()
        weekly.append(weekly_from_6h(da, "mean" if variable == "tas" else "sum").sel(dayofyear=need))
    weekly = xr.concat(weekly, dim=pd.Index(list(years), name="year"))
    out = []
    for doy in doys:
        sample = weekly.sel(dayofyear=[doy + o for o in WINDOW]).stack(sample=("year", "dayofyear"))
        out.append(sample.quantile([0.4, 0.6], dim="sample").mean("quantile"))
    by_doy = xr.concat(out, dim=pd.Index(doys, name="dayofyear"))
    da = by_doy.sel(dayofyear=[pd.Timestamp(d).dayofyear for d in dates]).rename(dayofyear="time")
    da = da.assign_coords(time=list(dates)).transpose("time", "latitude", "longitude")
    return regrid_to_aiwq(da)


def compare(pair, variable, candidate, references, masks, mondays, lags=LAGS):
    """Rows of candidate(monday + lag) - reference(monday), area-weighted by band and as a land RMS."""
    rows = []
    for monday in mondays:
        ref, w = references[monday], masks[monday]
        cand = on_grid(candidate, ref)
        for lag in lags:
            diff = cand.sel(time=monday + pd.Timedelta(days=lag), drop=True) - ref
            row = {"pair": pair, "variable": variable, "monday": monday, "lag": lag, "all": wmean(diff, w)}
            row.update({k: wmean(diff, band(w, *v)) for k, v in BANDS.items()})
            row["rms"] = float(np.sqrt(wmean(diff**2, w)))
            rows.append(row)
    return rows


def scan(obs_dir, mondays, thresholds=THRESHOLDS, lags=LAGS, variables=VARIABLES, training=False):
    lsm = load_land_sea_mask(obs_dir)
    dates = sorted({m + pd.Timedelta(days=lag) for m in mondays for lag in lags})
    rows = []
    with xr.open_dataset(thresholds) as cut:
        for variable in variables:
            obs, masks = {}, {}
            for monday in mondays:
                clim = load_clim(obs_dir, variable, monday)
                qdim = clim.dims[0]
                obs[monday] = median(clim)
                masks[monday] = weights(obs[monday], variable, lsm).where(clim.min(qdim) != clim.max(qdim), 0.0)
            cesm = cesm_medians(cut, variable, dates)
            rows += compare("cesm-vs-obs", variable, cesm, obs, masks, mondays, lags)
            if training and variable in TRAINING_VARS:
                train = training_medians(variable, dates)
                rows += compare("training-vs-obs", variable, train, obs, masks, mondays, lags)
                train_ref = {m: on_grid(train.sel(time=m, drop=True), obs[m]) for m in mondays}
                rows += compare("cesm-vs-training", variable, cesm, train_ref, masks, mondays, lags)
    return pd.DataFrame(rows)


def best_lags(mean_table):
    """Per pair and variable: the lag with the smallest RMS difference, and the lag where NH and SH offsets meet."""
    out = {}
    for (pair, variable), g in mean_table.groupby(["pair", "variable"], sort=False):
        g = g.set_index("lag")
        out[f"{pair} {variable}"] = {
            "min_rms": int(g["rms"].idxmin()),
            "nh_equals_sh": int((g["nh"] - g["sh"]).abs().idxmin()),
        }
    return out


def plot(mean_table, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"nh": "#2a78d6", "tropics": "#eb6834", "sh": "#1baf7a"}
    names = {"nh": "NH > 20°N", "tropics": "tropics", "sh": "SH < 20°S"}
    titles = {
        "cesm-vs-obs": "CESM thresholds − observed",
        "training-vs-obs": "CESM training data − observed",
        "cesm-vs-training": "CESM thresholds − CESM training data",
    }
    variables = [v for v in ("tas", "pr", "mslp") if v in set(mean_table["variable"])]
    pairs = list(dict.fromkeys(mean_table["pair"]))
    fig, axes = plt.subplots(
        len(pairs),
        len(variables),
        figsize=(4.0 * len(variables), 3.0 * len(pairs)),
        squeeze=False,
        constrained_layout=True,
    )
    for i, pair in enumerate(pairs):
        for j, variable in enumerate(variables):
            ax = axes[i, j]
            g = mean_table[(mean_table["pair"] == pair) & (mean_table["variable"] == variable)].sort_values("lag")
            if g.empty:
                ax.set_axis_off()
                continue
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
                    fontsize=7,
                    color="#444444",
                )
            ax.set_title(f"{titles[pair]}: {variable} ({UNITS[variable]})", fontsize=9)
            ax.set_xlim(g["lag"].min(), g["lag"].max() + 10)
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            if i == len(pairs) - 1:
                ax.set_xlabel("days added to the first source's date")
    axes[0, 0].legend(frameon=False, fontsize=7, loc="best")
    fig.suptitle("Weekly climatological medians at shifted dates (mean of four November weeks)", fontsize=10)
    fig.savefig(path, dpi=150)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--obs-dir", required=True)
    parser.add_argument("--mondays", nargs="+", required=True)
    parser.add_argument("--thresholds", default=THRESHOLDS)
    parser.add_argument("--training", action="store_true", help="add the CAMulator training-data comparisons")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    table = scan(args.obs_dir, [pd.Timestamp(m) for m in args.mondays], args.thresholds, training=args.training)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "threshold_lag.csv", index=False)
    mean = table.groupby(["pair", "variable", "lag"], sort=False)[["all", *BANDS, "rms"]].mean().reset_index()
    plot(mean, out / "threshold_lag.png")
    with pd.option_context("display.width", 200, "display.float_format", "{:+.3f}".format):
        for (pair, variable), g in mean.groupby(["pair", "variable"], sort=False):
            print(f"\n{pair}, {variable} ({UNITS[variable]}), mean over {len(args.mondays)} weeks, every 3 days:")
            print(g[g["lag"] % 3 == 0].drop(columns=["pair", "variable"]).to_string(index=False))
    print("\nBest lags:")
    for key, value in best_lags(mean).items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()

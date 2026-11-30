"""Do the CESM quintile thresholds cause the cold/dry shift that every arm shares?

The products put each member's weekly value in a quintile of jaye's 20-year **CESM** climatology, while AIWQ
scores the observation against its own 20-year **observed** (ERA5) climatology. If the two climatologies disagree,
every arm inherits the same shift, whatever its ICs or checkpoint. For each arm, week and variable, on the AIWQ
1.5 degree grid (tas and pr over land, mslp everywhere, latitude-weighted, points with missing obs left out):

* ``bias``: ensemble-mean weekly value minus the observed weekly value (absolute error of the forecast);
* ``offset``: CESM median minus observed-climatology median (median = mean of the 0.4 and 0.6 edges);
* ``anomaly_error``: ``bias - offset``, i.e. the forecast's anomaly from the CESM median minus the observed
  anomaly from the observed median - the error the products actually carry;
* observed category frequencies against the observed climatology (what is scored) and against the CESM
  thresholds (what the observation would be called in the CESM climate);
* RPSS of products classified against the CESM thresholds (``rpss_cesm``, a control for classifying on the
  1.5 degree grid; should be close to the production scores) and against the **observed** climatology
  (``rpss_obsclim``).

Precipitation is in mm/week throughout (the observation files say "m" but hold mm).

    python -m aiwq.threshold_check --init 2026-10-22 --obs-dir .../obs/20261022 \\
        --ensemble ep69=.../ensembles/20261022_00/ep69_fp32 --ensemble ep88=... --live-dir ... --out-dir ...
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aiwq.products import (
    QUINTILES,
    STATICS,
    THRESHOLDS,
    VARIABLES,
    regrid_to_aiwq,
    week_start,
    weekly_from_ensemble,
    weekly_from_live,
)
from aiwq.score import load_clim, load_land_sea_mask, load_obs, on_grid, rpss

# The AIWQ weekly pr observations and observed quintiles are labelled "m" but hold mm per week (mean ~15),
# the same units as the CESM thresholds and the forecast products, so nothing is rescaled.
BANDS = {"nh": (20.0, 90.0), "tropics": (-20.0, 20.0), "sh": (-90.0, -20.0)}


def weights(obs, variable, lsm):
    """cos(latitude), restricted to land (mask >= 0.5) for tas and pr, zero where the observation is missing."""
    w = np.cos(np.deg2rad(obs["latitude"])) * xr.ones_like(obs)
    if variable in ("tas", "pr"):
        w = w.where(on_grid(lsm, obs) >= 0.5, 0.0)
    return w.where(np.isfinite(obs), 0.0)


def wmean(da, w):
    return float((da.fillna(0.0) * w).sum(("latitude", "longitude")) / w.sum())


def category(values, cutoffs):
    """Quintile index 0..4 of ``values`` against ``cutoffs`` (first dim: the 0.2, 0.4, 0.6, 0.8 edges)."""
    qdim = cutoffs.dims[0]
    return sum(xr.where(values >= cutoffs.isel({qdim: i}, drop=True), 1, 0) for i in range(4))


def probabilities(members, cutoffs):
    """Fraction of members in each quintile, (quintile, latitude, longitude)."""
    cat = category(members, cutoffs)
    probs = [xr.where(cat == k, 1.0, 0.0).mean("member") for k in range(5)]
    return xr.concat(probs, dim=pd.Index(QUINTILES, name="quintile")).transpose("quintile", "latitude", "longitude")


def median(cutoffs):
    qdim = cutoffs.dims[0]
    return 0.5 * (cutoffs.isel({qdim: 1}, drop=True) + cutoffs.isel({qdim: 2}, drop=True))


def band(w, lo, hi):
    lat = w["latitude"]
    return w.where((lat >= lo) & (lat <= hi), 0.0)


def frequencies(cat, w):
    return [wmean(xr.where(cat == k, 1.0, 0.0), w) for k in range(5)]


def check(weekly_by_arm, init, obs_dir, thresholds=THRESHOLDS):
    """One row per arm, week and variable."""
    lsm = load_land_sea_mask(obs_dir)
    rows = []
    with xr.open_dataset(thresholds) as cut:
        for week in sorted({w for weekly in weekly_by_arm.values() for w in weekly}):
            monday = week_start(init, week)
            cesm_week = cut.sel(time=monday).load()
            for variable in VARIABLES:
                obs = load_obs(obs_dir, variable, monday)
                clim = load_clim(obs_dir, variable, monday)
                cesm = on_grid(regrid_to_aiwq(cesm_week[variable].transpose("quantile", "latitude", "longitude")), obs)
                w = weights(obs, variable, lsm)
                # as AI_WQ_package's conditional_obs_probs: points whose observed edges are all equal (0 mm deserts) drop out
                qdim = clim.dims[0]
                w = w.where(clim.min(qdim) != clim.max(qdim), 0.0)
                offset = wmean(median(cesm) - median(clim), w)
                offset_bands = {
                    f"offset_{k}": wmean(median(cesm) - median(clim), band(w, *v)) for k, v in BANDS.items()
                }
                obs_vs_clim = frequencies(category(obs, clim), w)
                obs_vs_cesm = frequencies(category(obs, cesm), w)
                for label, weekly in weekly_by_arm.items():
                    if week not in weekly:
                        continue
                    members = on_grid(regrid_to_aiwq(weekly[week][variable].load()), obs)
                    bias = wmean(members.mean("member") - obs, w)
                    p_cesm, p_clim = probabilities(members, cesm), probabilities(members, clim)
                    rows.append(
                        {
                            "arm": label,
                            "week": week,
                            "variable": variable,
                            "bias": bias,
                            "offset": offset,
                            "anomaly_error": bias - offset,
                            **offset_bands,
                            "obs_vs_obsclim": obs_vs_clim,
                            "obs_vs_cesm": obs_vs_cesm,
                            "fc_vs_cesm": [wmean(p_cesm.sel(quintile=q), w) for q in QUINTILES],
                            "fc_vs_obsclim": [wmean(p_clim.sel(quintile=q), w) for q in QUINTILES],
                            "rpss_cesm": rpss(p_cesm, obs, clim, variable, lsm),
                            "rpss_obsclim": rpss(p_clim, obs, clim, variable, lsm),
                        }
                    )
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", required=True)
    parser.add_argument("--obs-dir", required=True)
    parser.add_argument("--ensemble", action="append", default=[], help="label=aiwq.rollout output directory")
    parser.add_argument("--live-dir", help="live per-step files for this init (adds the 'live' arm)")
    parser.add_argument("--weeks", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--thresholds", default=THRESHOLDS)
    parser.add_argument("--statics", default=STATICS)
    parser.add_argument("--nprocs", type=int, default=16)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    weekly_by_arm = {}
    if args.live_dir:
        weekly_by_arm["live"] = weekly_from_live(args.live_dir, args.init, args.weeks, nprocs=args.nprocs)
    with xr.open_dataset(args.statics) as statics:
        statics = statics[["PHIS", "hyai", "hybi"]].load()
    for spec in args.ensemble:
        label, directory = spec.split("=", 1)
        ens = xr.open_mfdataset(sorted(glob.glob(str(Path(directory) / "part_*.zarr"))), engine="zarr")
        weekly_by_arm[label] = {w: weekly_from_ensemble(ens, args.init, w, statics) for w in args.weeks}
    table = check(weekly_by_arm, args.init, args.obs_dir, args.thresholds)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "threshold_check.csv", index=False)
    fmt = lambda xs: " ".join(f"{x:.2f}" for x in xs)  # noqa: E731
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.float_format", "{:+.3f}".format):
        print("Bias decomposition (tas K, pr mm/week, mslp Pa): bias = offset + anomaly_error")
        print(
            table.pivot_table(index=["variable", "week", "arm"], values=["bias", "offset", "anomaly_error"])[
                ["bias", "offset", "anomaly_error"]
            ].to_string()
        )
        print("\nCESM median minus observed median by latitude band (NH > 20N, tropics, SH < 20S)")
        bands = [f"offset_{k}" for k in BANDS]
        print(table.pivot_table(index=["variable", "week"], values=bands)[bands].to_string())
        print("\nRPSS: products against the CESM thresholds (control) vs against the observed climatology")
        print(
            table.pivot_table(
                index=["variable", "week"], columns="arm", values=["rpss_cesm", "rpss_obsclim"]
            ).to_string()
        )
    print("\nMean category frequencies (bins 1-5):")
    for (variable, week), g in table.groupby(["variable", "week"], sort=False):
        first = g.iloc[0]
        print(
            f"{variable} week {week}: obs vs obs clim {fmt(first.obs_vs_obsclim)} | obs vs CESM {fmt(first.obs_vs_cesm)}"
        )
        for row in g.itertuples():
            print(f"    {row.arm:5s} fc vs CESM {fmt(row.fc_vs_cesm)} | fc vs obs clim {fmt(row.fc_vs_obsclim)}")


if __name__ == "__main__":
    main()

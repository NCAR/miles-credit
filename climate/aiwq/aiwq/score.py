"""Score AIWQ quintile-probability products against the official AI Weather Quest observations.

The observed category of each week comes from the weekly observation and the observed 20-year quintile
climatology (``conditional_obs_probs``); the ranked probability skill score against climatological 0.2
probabilities comes from ``work_out_RPSS`` - both from the AIWQ package (``AI_WQ_package.forecast_evaluation``),
as the competition scores: tas and pr over land (land-sea mask >= 0.5), mslp everywhere, latitude-weighted
global means. The observation files are those ``scripts/fetch_aiwq_obs.py`` downloads, read the way the
package's download functions read them.

    python -m aiwq.score --init 2026-10-22 --obs-dir .../obs/20261022 \\
        --arm live=.../submitted_forecasts --arm ep88=.../products/20261022/ep88_fp32 \\
        --arm ep69=.../products/20261022/ep69_fp32 --csv rpss.csv
"""

import argparse
from pathlib import Path

import pandas as pd
import xarray as xr

from aiwq.products import VARIABLES, product_name, week_start

OBS_FILE = {
    "tas": "tas_obs_WEEKLYMEAN_{date}.nc",
    "mslp": "mslp_obs_WEEKLYMEAN_{date}.nc",
    "pr": "pr_obs_WEEKLYSUM_{date}.nc",
}
CLIM_FILE = {
    "tas": "tas_20yrCLIM_WEEKLYMEAN_quintiles_{date}.nc",
    "mslp": "mslp_20yrCLIM_WEEKLYMEAN_quintiles_{date}.nc",
    "pr": "pr_20yrCLIM_WEEKLYSUM_quintiles_{date}.nc",
}
LAND_SEA_MASK = "land_sea_mask_1pt5DEG.nc"


def _latlon(da):
    return da.rename({k: v for k, v in (("lat", "latitude"), ("lon", "longitude")) if k in da.dims})


def load_obs(obs_dir, variable, monday):
    """Weekly observation, as ``retrieve_weekly_obs`` returns it."""
    ds = xr.open_dataset(Path(obs_dir) / OBS_FILE[variable].format(date=f"{monday:%Y%m%d}")).squeeze()
    try:
        da = ds.drop_dims("bnds").drop_vars("time_bnds", errors="ignore").to_array().squeeze()
    except ValueError:
        da = ds.to_array().squeeze()
    return _latlon(da).load()


def load_clim(obs_dir, variable, monday):
    """Observed 20-year quintile bounds, as ``retrieve_20yr_quantile_clim`` returns them (quantile first)."""
    da = _latlon(xr.open_dataarray(Path(obs_dir) / CLIM_FILE[variable].format(date=f"{monday:%Y%m%d}")).squeeze())
    qdim = next(d for d in da.dims if d in ("quantile", "quintile"))
    return da.transpose(qdim, ...).load()


def load_land_sea_mask(obs_dir):
    da = xr.open_dataarray(Path(obs_dir) / LAND_SEA_MASK).squeeze()
    return _latlon(da.reset_coords("time", drop=True) if "time" in da.coords else da).load()


def on_grid(da, ref):
    """``da`` on ``ref``'s latitude/longitude (same 1.5 degree points, either latitude order)."""
    out = da.sel(latitude=ref["latitude"].values, longitude=ref["longitude"].values, method="nearest", tolerance=1e-6)
    return out.assign_coords(latitude=ref["latitude"].values, longitude=ref["longitude"].values)


def rpss(forecast, obs, clim, variable, land_sea_mask):
    """RPSS of one product file (quintile, latitude, longitude) against one week's observation."""
    from AI_WQ_package.forecast_evaluation import conditional_obs_probs, work_out_RPSS

    obs_pbs = conditional_obs_probs(obs, clim)
    fc = on_grid(forecast, obs).transpose("quintile", "latitude", "longitude")
    obs_pbs = obs_pbs.rename({obs_pbs.dims[0]: "quintile"}).assign_coords(quintile=fc["quintile"].values)
    return float(work_out_RPSS(fc, obs_pbs, variable, on_grid(land_sea_mask, obs)).compute())


def score(arms, obs_dir, init, weeks=(3, 4)):
    """RPSS for every arm (label -> product directory), variable and week."""
    lsm = load_land_sea_mask(obs_dir)
    rows = []
    for week in weeks:
        monday = week_start(init, week)
        for variable in VARIABLES:
            obs, clim = load_obs(obs_dir, variable, monday), load_clim(obs_dir, variable, monday)
            for label, directory in arms.items():
                forecast = xr.open_dataarray(Path(directory) / product_name(variable, init, week)).load()
                rows.append(
                    {"arm": label, "variable": variable, "week": week, "rpss": rpss(forecast, obs, clim, variable, lsm)}
                )
    table = pd.DataFrame(rows)
    return table.pivot_table(index=["variable", "week"], columns="arm", values="rpss")[list(arms)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", required=True)
    parser.add_argument("--obs-dir", required=True)
    parser.add_argument("--arm", action="append", required=True, help="label=product directory (repeatable)")
    parser.add_argument("--weeks", type=int, nargs="+", default=[3, 4])
    parser.add_argument("--csv")
    args = parser.parse_args(argv)
    arms = dict(a.split("=", 1) for a in args.arm)
    table = score(arms, args.obs_dir, args.init, args.weeks)
    with pd.option_context("display.float_format", "{:+.4f}".format):
        print(table.to_string())
    if args.csv:
        table.to_csv(args.csv)


if __name__ == "__main__":
    main()

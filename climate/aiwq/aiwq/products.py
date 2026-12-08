"""AIWQ products: weekly means/sums of an ensemble, quintile probabilities, and the 1.5 degree AIWQ grid.

Weekly windows follow the 20-year CESM thresholds (``/glade/work/jaye/aiwq/aiwq.20yr.quintiles.weekly.nc``,
notebook ``5_category_edges_weekly.ipynb``): a day ``D`` is the mean (sum for precipitation) of the four 6-hourly
valid times ``D 06Z .. D+1 00Z`` (``resample(time="D", closed="right")``), and a week is the 7 days starting on its
Monday (``rolling(7).shift(-6)``), the date the thresholds are labelled by. Week ``k`` of a forecast starts on the
first Monday after the initialization plus ``7 (k - 1)`` days (AIWQ weeks 3 and 4 are the submitted periods 1, 2).
The thresholds file covers 2025-08-01 to 2026-12-31; a week outside it uses the same calendar day of the nearest
year it covers (``threshold_date``).

* ``tas``: weekly mean of ``TREFHT`` (K).
* ``pr``: weekly sum of ``PRECT`` (m per 6 h in the CAMulator data) x 1000 (mm per week).
* ``mslp``: weekly mean of daily MSLP computed, as for the thresholds, from daily-mean PS and daily-mean
  lowest-level temperature with CAM's ``cpslec`` (Trenberth et al. 1993) formula, which samples the pressure
  of level 30 (~976 hPa, the level nearest 150 m above ground) with the temperature of level 31 (~992 hPa).
  ``mslp_cam`` reproduces the thresholds' ``mean_sea_level_pressure`` to 4e-4 Pa on 2010 CESM daily means.

Quintile probabilities are the fraction of members in each of the five bins defined by the four thresholds
(``< q20``, ``[q20, q40)``, ..., ``>= q80``), then regridded bilinearly (xESMF) to the AIWQ 1.5 degree grid, as
the live ``prepare_forecast.py`` did. ``--live-dir`` rebuilds products from the live pipeline's per-step files
with the live windows and its precomputed MSLP (to check this code against the files that were submitted).

    python -m aiwq.products build --ensemble .../ensembles/20261022_00/ep69_fp32 --init 2026-10-22 --out-dir ...
    python -m aiwq.products build --live-dir .../AIWQ_rollout/camulator/2026-10-22/2026-10-22T00Z --init 2026-10-22 ...
    python -m aiwq.products compare .../products/ep69_fp32 .../submitted_forecasts --init 2026-10-22
"""

import argparse
import glob
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

THRESHOLDS = "/glade/work/jaye/aiwq/aiwq.20yr.quintiles.weekly.nc"
STATICS = "/glade/campaign/cisl/aiml/wchapman/MLWPS/STAGING/b.e21.CREDIT_climate.statics_1.0deg_32levs_latlon_F32_hyai_fixed.nc"
VARIABLES = ("tas", "pr", "mslp")
QUINTILES = [0.2, 0.4, 0.6, 0.8, 1.0]
RD, GRAVITY, LAPSE_RATE = 287.05, 9.80665, 0.0065  # the thresholds' physics_constants
MSLP_PRESSURE_LEVEL = 30  # level whose pressure the thresholds' MSLP samples (nearest 150 m above ground)


def week_start(init, week):
    """Monday starting forecast week ``week`` (1-based): the first Monday after ``init`` plus 7 (week - 1) days."""
    init = pd.Timestamp(init).normalize()
    days_to_monday = (7 - init.weekday()) % 7 or 7
    return init + pd.Timedelta(days=days_to_monday + 7 * (week - 1))


def product_name(variable, init, week):
    start = week_start(init, week)
    end = start + pd.Timedelta(days=6)
    return f"{variable}_init{pd.Timestamp(init):%Y%m%d}_forecast{start:%Y%m%d}-{end:%Y%m%d}.nc"


def threshold_date(times, day):
    """The thresholds' date for a week starting on ``day``: ``day`` itself when the file has it, otherwise the same
    calendar day (29 Feb as 28 Feb) in the nearest year the file covers, the later one on a tie.

    Each date's thresholds are a 20-year CESM climatology, so they move little from one year to the next: between
    the file's 2025 and 2026 values for the same day the median shift is about 4% of the 20-80% width (tas 0.04-0.09
    K, pr 0.1-0.3 mm/week, mslp 7-28 Pa). The source CESM years needed to extend the file are purged.
    """
    times = pd.DatetimeIndex(times)
    day = pd.Timestamp(day).normalize()
    if day in times:
        return day
    month, dom = day.month, 28 if (day.month, day.day) == (2, 29) else day.day
    for year in sorted(set(times.year), key=lambda y: (abs(y - day.year), -y)):
        candidate = pd.Timestamp(year=year, month=month, day=dom)
        if candidate in times:
            return candidate
    raise ValueError(f"the thresholds file has no {month:02d}-{dom:02d} in any year")


def mslp_cam(ps, t_bottom, p_level, phis):
    """CAM ``cpslec`` mean sea level pressure (Pa), vectorized; see the module docstring."""
    alpha = LAPSE_RATE * RD / GRAVITY
    ts = t_bottom + alpha * t_bottom * (ps / p_level - 1.0)
    tsl = ts + LAPSE_RATE * phis / GRAVITY
    case1 = (ts <= 290.5) & (tsl > 290.5)
    case2 = (ts > 290.5) & (tsl > 290.5)
    gamma = np.where(case1, GRAVITY / np.where(phis == 0, 1.0, phis) * (290.5 - ts), np.where(case2, 0.0, LAPSE_RATE))
    ts = np.where(case2, 0.5 * (290.5 + ts), np.where(~case1 & ~case2 & (ts < 255.0), 0.5 * (255.0 + ts), ts))
    beta = phis / (RD * ts)
    x = gamma * phis / (GRAVITY * ts)
    return np.where(np.abs(phis / GRAVITY) < 1e-4, ps, ps * np.exp(beta * (1.0 - x / 2.0 + x**2 / 3.0)))


def level_pressure(ps, statics, level=MSLP_PRESSURE_LEVEL):
    """Mid-level pressure (Pa) of ``level`` from the interface coefficients (hyai in Pa)."""
    a = 0.5 * (statics["hyai"].values[level] + statics["hyai"].values[level + 1])
    b = 0.5 * (statics["hybi"].values[level] + statics["hybi"].values[level + 1])
    return a + b * ps


def weekly_from_ensemble(ens, init, week, statics):
    """Weekly tas, pr, mslp per member from an ``aiwq.rollout`` ensemble (daily-mean fields, day coordinate)."""
    start = week_start(init, week)
    days = slice(start, start + pd.Timedelta(days=6))
    sel = ens[["TREFHT_daily", "PRECT_daily", "PS_daily", "T_bottom_daily"]].sel(day=days)
    if sel.sizes["day"] != 7:
        raise ValueError(f"week {week} ({start:%Y-%m-%d}) needs 7 days, the ensemble has {sel.sizes['day']}")
    ps = sel["PS_daily"].astype("float64")
    mslp = xr.apply_ufunc(
        mslp_cam,
        ps,
        sel["T_bottom_daily"].astype("float64"),
        level_pressure(ps, statics),
        statics["PHIS"].astype("float64"),
        dask="parallelized",
        output_dtypes=[np.float64],
    )
    return {
        "tas": sel["TREFHT_daily"].mean("day"),
        "pr": (sel["PRECT_daily"] * 4.0).sum("day") * 1000.0,  # daily mean of 4 accumulations -> daily sum, m -> mm
        "mslp": mslp.mean("day"),
    }


def _live_member(member, live_dir, init, weeks):
    """One member's weekly fields with the live ``prepare_forecast.py`` windows and arithmetic."""
    files = sorted(glob.glob(str(Path(live_dir) / f"pred_{member:03d}_*.nc")))
    if not files:
        raise FileNotFoundError(f"no live files for member {member} in {live_dir}")
    data = xr.concat([xr.open_dataset(f) for f in files], dim="time")
    out = {}
    for week in weeks:
        first = week_start(init, week)
        last = first + pd.Timedelta(days=6, hours=18)
        out[week] = {
            "tas": data["TREFHT"].sel(time=slice(first, last)).mean("time").load(),
            "pr": (data["PRECT"].sel(time=slice(first, last + pd.Timedelta(hours=18))).sum("time") * 1000).load(),
            "mslp": data["mean_sea_level_pressure"].sel(time=slice(first, last)).mean("time").load(),
        }
    return out


def weekly_from_live(live_dir, init, weeks, members=range(1, 342), nprocs=1):
    """Weekly fields per member from the live pipeline's per-step files, with the live windows (for checks)."""
    with Pool(nprocs) as pool:
        per_member = pool.map(partial(_live_member, live_dir=live_dir, init=init, weeks=weeks), list(members))
    index = pd.Index(list(members), name="member")
    return {week: {v: xr.concat([m[week][v] for m in per_member], dim=index) for v in VARIABLES} for week in weeks}


def quintile_probabilities(field, cutoffs):
    """Fraction of members in each quintile bin; ``cutoffs`` has a ``quantile`` dim of 0.2, 0.4, 0.6, 0.8."""
    q = [cutoffs.sel(quantile=p, drop=True) for p in (0.2, 0.4, 0.6, 0.8)]
    n = field.sizes["member"]
    bins = [
        field < q[0],
        (field >= q[0]) & (field < q[1]),
        (field >= q[1]) & (field < q[2]),
        (field >= q[2]) & (field < q[3]),
        field >= q[3],
    ]
    probs = [xr.where(b, 1, 0).sum("member") / n for b in bins]
    return xr.concat(probs, dim=pd.Index(QUINTILES, name="quintile")).transpose("quintile", "latitude", "longitude")


_REGRIDDERS = {}


def regrid_to_aiwq(da):
    """Bilinear (xESMF) regrid to the AIWQ grid: latitude -90..90 and longitude 0..358.5 every 1.5 degrees."""
    import xesmf as xe

    key = (tuple(da["latitude"].values), tuple(da["longitude"].values))
    if key not in _REGRIDDERS:
        ds_in = xr.Dataset({"latitude": da["latitude"], "longitude": da["longitude"]})
        ds_out = xr.Dataset(
            {
                "latitude": (["latitude"], np.arange(-90, 91.5, 1.5)),
                "longitude": (["longitude"], np.arange(0, 360, 1.5)),
            }
        )
        _REGRIDDERS[key] = xe.Regridder(ds_in, ds_out, "bilinear")
    return _REGRIDDERS[key](da, keep_attrs=True)


def build(weekly, init, out_dir, thresholds=THRESHOLDS):
    """Write the regridded quintile-probability file of each variable and week; returns the paths."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with xr.open_dataset(thresholds) as cut:
        times = cut.indexes["time"]
        for week, fields in weekly.items():
            start = week_start(init, week)
            used = threshold_date(times, start)
            if used != start:
                print(
                    f"Week {week} ({start:%Y-%m-%d}): thresholds of {used:%Y-%m-%d} (the file ends {times[-1]:%Y-%m-%d})"
                )
            cutoffs = cut.sel(time=used).load()
            for variable in VARIABLES:
                probs = quintile_probabilities(fields[variable].load(), cutoffs[variable])
                out = regrid_to_aiwq(probs).rename(variable)
                out.attrs["thresholds_date"] = f"{used:%Y-%m-%d}"
                path = out_dir / product_name(variable, init, week)
                out.to_netcdf(path)
                paths.append(path)
    return paths


def compare(dir_a, dir_b, init, weeks=(3, 4)):
    """Per product file: max |a - b| and the number of grid points that differ."""
    rows = []
    for week in weeks:
        for variable in VARIABLES:
            name = product_name(variable, init, week)
            a = xr.open_dataarray(Path(dir_a) / name)
            b = xr.open_dataarray(Path(dir_b) / name)
            diff = np.abs(a.values - b.values)
            rows.append(
                {
                    "file": name,
                    "max_abs_diff": float(diff.max()),
                    "points_differing": int((diff > 1e-6).sum()),
                    "points": diff.size,
                }
            )
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    src = b.add_mutually_exclusive_group(required=True)
    src.add_argument("--ensemble", help="aiwq.rollout output directory (part_*.zarr)")
    src.add_argument("--live-dir", help="live pipeline per-step files for one init (live windows and MSLP)")
    b.add_argument("--init", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--weeks", type=int, nargs="+", default=[3, 4])
    b.add_argument("--thresholds", default=THRESHOLDS)
    b.add_argument("--statics", default=STATICS)
    b.add_argument("--nprocs", type=int, default=8)
    c = sub.add_parser("compare")
    c.add_argument("dir_a")
    c.add_argument("dir_b")
    c.add_argument("--init", required=True)
    c.add_argument("--weeks", type=int, nargs="+", default=[3, 4])
    args = parser.parse_args(argv)
    if args.command == "compare":
        print(compare(args.dir_a, args.dir_b, args.init, args.weeks).to_string(index=False))
        return
    if args.ensemble:
        ens = xr.open_mfdataset(sorted(glob.glob(str(Path(args.ensemble) / "part_*.zarr"))), engine="zarr")
        members = ens["member"].values.tolist()
        if len(set(members)) != len(members):
            raise ValueError("duplicate members in the ensemble parts")
        if sorted(members) != list(range(1, 342)):
            print(f"WARNING: {len(members)} of 341 members present")
        print(
            f"{len(members)} members, days {pd.Timestamp(ens['day'].values[0]):%Y-%m-%d}..{pd.Timestamp(ens['day'].values[-1]):%Y-%m-%d}"
        )
        with xr.open_dataset(args.statics) as statics:
            statics = statics[["PHIS", "hyai", "hybi"]].load()
        weekly = {w: weekly_from_ensemble(ens, args.init, w, statics) for w in args.weeks}
    else:
        weekly = weekly_from_live(args.live_dir, args.init, args.weeks, nprocs=args.nprocs)
    for path in build(weekly, args.init, args.out_dir, args.thresholds):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()

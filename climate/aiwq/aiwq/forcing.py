"""Dynamic forcing for one AIWQ initialization: SOLIN, SST, ICEFRAC and co2vmr_3d on the CAM grid, 6-hourly.

* ``SOLIN`` and ``co2vmr_3d`` come from the CESM run file of the matching year, matched by month, day and hour
  (the run uses a noleap calendar; 29 February takes 28 February's values). If that year's file does not exist,
  the latest earlier year is used instead: SOLIN (and the land mask) as they are, since they change by ~0.03% a
  year, and co2vmr_3d raised by the source year's own annual increase per year of difference (~3 ppm/yr in
  2026). Substitutions are recorded in the ``cesm_year_substitutions`` attribute. NaN in the selected values
  raises (the 2025 file is mostly NaN).
* ``SST`` and ``ICEFRAC`` are the GEFS control member's initial values, held fixed for the whole forecast
  (decision A, 2026-11-24), written with the training data's conventions:

  - SST over open water is GEFS ``tref``, used only where the regridded GEFS cell is pure water
    (``LANDFRAC`` = regridded ``slmsk`` below ``coast_tol`` and ``ICEFRAC`` below 0.01). Ice-free CESM-ocean
    cells that GEFS treats partly as land would otherwise carry land skin temperatures (up to 325 K), so they
    take the mean of neighbouring open-water values instead.
  - SST is floored at 273.0 K, as in training (sea ice and freezing water sit at exactly 273.0; ``tsea`` and
    ``tref`` under ice are the ice-surface temperature, down to ~236 K).
  - Land, i.e. where the CESM SST is the 283.0 K fill at the initial time, is 283.0 K.
  - ICEFRAC is GEFS ``fice`` clipped to [0, 1], and 0 on land (training has no ice on land).

    python -m aiwq.forcing --init 2026-10-22 --ic .../ics/gefs.20261022/00/gefs_cam_c00.nc \\
        --cesm-template '.../S2Socnlndatm_MLdata/b.e21.CREDIT_climate_branch_allvars_{year}.zarr' \\
        --out .../forcing/cam_forcing_20261022.nc [--old .../GEFSicefracandsst_2026-10-22.zarr]
"""

import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr

LAND_FILL = 283.0
SST_FLOOR = 273.0
TRAINING_SST_MAX = 305.3  # largest training SST seen (1990/2000/2010 samples), only reported, not enforced
CESM_VARIABLES = ("SOLIN", "co2vmr_3d")


def _open(path):
    return xr.open_zarr(path) if path.rstrip("/").endswith(".zarr") else xr.open_dataset(path)


def fill_from_neighbours(field, targets, max_iter=200):
    """Fill ``targets`` (NaN in ``field``) with the mean of their valid 8-neighbours, growing inward until done.

    Longitude is periodic; latitude is not. Returns the filled copy and the number of target points still empty.
    """
    out = np.array(field, dtype=np.float64)
    out[targets] = np.nan
    todo = targets.copy()
    for _ in range(max_iter):
        if not todo.any():
            break
        valid = ~np.isnan(out)
        padded = np.pad(np.where(valid, out, 0.0), ((1, 1), (0, 0)))
        counts = np.pad(valid.astype(float), ((1, 1), (0, 0)))
        total, n = np.zeros_like(out), np.zeros_like(out)
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                if dj == 0 and di == 0:
                    continue
                total += np.roll(padded, di, axis=1)[1 + dj : padded.shape[0] - 1 + dj]
                n += np.roll(counts, di, axis=1)[1 + dj : counts.shape[0] - 1 + dj]
        ready = todo & (n > 0)
        if not ready.any():
            break
        out[ready] = total[ready] / n[ready]
        todo &= ~ready
    return out, int(todo.sum())


def ocean_sst(tref, gefs_landfrac, gefs_icefrac, cesm_land, coast_tol=0.05):
    """SST on the CAM grid from GEFS ``tref`` with the training conventions (see the module docstring).

    Returns the SST field and the number of coastal cells filled from neighbours.
    """
    coastal = (~cesm_land) & (gefs_icefrac < 0.01) & (gefs_landfrac > coast_tol)
    # Floor first so ice cells (ice-surface temperatures) feed the fill as 273 K freezing water.
    value = np.maximum(np.array(tref, dtype=np.float64), SST_FLOOR)
    value[cesm_land] = np.nan  # land never feeds the fill
    value, left = fill_from_neighbours(value, coastal)
    if left:
        raise ValueError(f"{left} coastal SST points have no open-water neighbours to fill from")
    sst = np.maximum(value, SST_FLOOR)
    sst[cesm_land] = LAND_FILL
    return sst, int(coastal.sum())


def available_year(cesm_template, year, max_back=10):
    """The requested year if its CESM file exists, else the latest earlier year that does."""
    for candidate in range(year, year - max_back - 1, -1):
        if os.path.exists(cesm_template.format(year=candidate)):
            return candidate
    raise FileNotFoundError(f"no CESM file for {year} or the {max_back} years before: {cesm_template}")


def co2_annual_increase(ds, name="co2vmr_3d", steps_per_year=1460):
    """Annual increase of the (spatially uniform) CO2 mixing ratio from the first and last times of one run year."""
    n = ds.sizes["time"]
    ends = ds[name].isel(time=[0, n - 1]).mean(("latitude", "longitude")).values
    if np.isnan(ends).any():
        raise ValueError(f"{name} is NaN at the start or end of the source year; cannot extrapolate CO2")
    return float(ends[1] - ends[0]) / ((n - 1) / steps_per_year)


def cesm_at(times, cesm_template, variables=CESM_VARIABLES, substitutions=None):
    """Values of ``variables`` from the CESM run (noleap) at each Gregorian time, matched by (month, day, hour).

    A missing year's file is replaced by the latest earlier year (see the module docstring); each replacement is
    appended to ``substitutions`` if a list is given.
    """
    pieces = {v: [] for v in variables}
    for year, group in pd.Series(times, index=times).groupby(times.year):
        source = available_year(cesm_template, year)
        path = cesm_template.format(year=source)
        ds = _open(path)
        index = {(t.month, t.day, t.hour): i for i, t in enumerate(ds["time"].values)}
        rows = []
        for t in group.index:
            month, day = (2, 28) if (t.month, t.day) == (2, 29) else (t.month, t.day)
            rows.append(index[(month, day, t.hour)])
        sub = ds[list(variables)].isel(time=rows).load()
        values = {v: sub[v].values for v in variables}
        if source != year:
            note = f"{year} <- {source}"
            if "co2vmr_3d" in values:
                increase = co2_annual_increase(ds)
                values["co2vmr_3d"] = values["co2vmr_3d"] + increase * (year - source)
                note += f" (co2vmr_3d + {increase * (year - source):.3e})"
            if substitutions is not None:
                substitutions.append(note)
        for v in variables:
            if np.isnan(values[v]).any():
                raise ValueError(
                    f"{v} is NaN at {int(np.isnan(values[v]).any(axis=(1, 2)).sum())} requested times in {path}"
                )
            pieces[v].append(values[v])
    return {v: np.concatenate(pieces[v]) for v in variables}


def build_forcing(init, ic_path, cesm_template, steps=129, timestep="6h", coast_tol=0.05):
    """Return the forcing Dataset (``steps`` times from ``init``) for one initialization."""
    times = pd.date_range(pd.Timestamp(init), periods=steps, freq=timestep)
    with xr.open_dataset(ic_path) as ic:
        ic = ic.isel(time=0).load()
    lat, lon = ic["latitude"].values, ic["longitude"].values
    with _open(cesm_template.format(year=times[0].year)) as first:
        if not (np.allclose(first["latitude"].values, lat) and np.allclose(first["longitude"].values, lon)):
            raise ValueError("CESM forcing grid does not match the IC grid")
    substitutions = []
    cesm = cesm_at(times, cesm_template, (*CESM_VARIABLES, "SST"), substitutions)
    cesm_land = np.isclose(cesm["SST"][0], LAND_FILL)
    sst, n_filled = ocean_sst(ic["tref"].values, ic["LANDFRAC"].values, ic["ICEFRAC"].values, cesm_land, coast_tol)
    ice = np.clip(ic["ICEFRAC"].values, 0.0, 1.0)
    ice[cesm_land] = 0.0
    dims = ("time", "latitude", "longitude")
    ds = xr.Dataset(
        {
            "SOLIN": (dims, cesm["SOLIN"]),
            "co2vmr_3d": (dims, cesm["co2vmr_3d"]),
            "SST": (dims, np.broadcast_to(sst, (steps, *sst.shape))),
            "ICEFRAC": (dims, np.broadcast_to(ice, (steps, *ice.shape))),
        },
        coords={"time": times, "latitude": lat, "longitude": lon},
    ).astype(np.float32)
    ds["SST"].attrs.update(
        units="K",
        note="GEFS c00 tref at init held fixed; open water only, coast cells filled from neighbours, "
        "floor 273.0 K, land 283.0 K",
        coastal_cells_filled=n_filled,
    )
    ds["ICEFRAC"].attrs.update(note="GEFS c00 fice at init held fixed, clipped to [0, 1], 0 on land")
    ds.attrs.update(
        init=str(times[0]),
        ic=str(ic_path),
        cesm_template=cesm_template,
        cesm_year_substitutions="; ".join(substitutions) or "none",
    )
    return ds


def compare_with_old(new, old_path):
    """Differences from the live pipeline's forcing file (same init): one line per check."""
    old = _open(old_path).isel(time=slice(0, new.sizes["time"])).load()
    land = np.isclose(new["SST"].values[0], LAND_FILL)
    lines = []
    for v in ("SOLIN", "co2vmr_3d"):
        lines.append(f"{v}: max |new - live| = {float(np.abs(new[v].values - old[v].values).max()):.3g}")
    old_sst, new_sst = old["SST"].values[0], new["SST"].values[0]
    for name, sel in (
        ("ocean, live >= 273", (~land) & (old_sst >= SST_FLOOR)),
        ("ocean, live < 273", (~land) & (old_sst < SST_FLOOR)),
    ):
        d = (new_sst - old_sst)[sel]
        lines.append(
            f"SST {name}: {sel.sum()} points, new - live mean {d.mean():+.2f} K, max |.| {np.abs(d).max():.2f} K"
        )
    lines.append(
        f"ICEFRAC on land: live max {old['ICEFRAC'].values[0][land].max():.2f}, new max {new['ICEFRAC'].values[0][land].max():.2f}"
    )
    return lines


def summary(ds):
    """Convention checks on a forcing Dataset: one line per check."""
    sst, ice = ds["SST"].values, ds["ICEFRAC"].values
    land = np.isclose(sst[0], LAND_FILL)
    ocean = sst[0][~land]
    return [
        f"times: {ds.sizes['time']} from {pd.Timestamp(ds['time'].values[0])} to {pd.Timestamp(ds['time'].values[-1])}",
        f"land (283 K) points: {int(land.sum())}",
        f"ocean SST: min {ocean.min():.2f} K, max {ocean.max():.2f} K, above {TRAINING_SST_MAX} K: {int((ocean > TRAINING_SST_MAX).sum())}",
        f"SST below {SST_FLOOR} K: {int((sst < SST_FLOOR).sum())}",
        f"ICEFRAC on land: max {ice[0][land].max():.3f}; ICEFRAC range {ice.min():.2f}..{ice.max():.2f}",
        f"coastal cells filled from neighbours: {ds['SST'].attrs['coastal_cells_filled']}",
        f"CESM year substitutions: {ds.attrs.get('cesm_year_substitutions', 'none')}",
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", required=True)
    parser.add_argument("--ic", required=True, help="aiwq.ics file of the GEFS control member (c00)")
    parser.add_argument("--cesm-template", required=True, help="CESM run file path with {year}")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=129)
    parser.add_argument("--old", help="live pipeline forcing file for the same init, to compare against")
    args = parser.parse_args(argv)
    ds = build_forcing(args.init, args.ic, args.cesm_template, steps=args.steps)
    ds.to_netcdf(args.out, encoding={v: {"zlib": True, "complevel": 1} for v in ds.data_vars})
    print(f"Wrote {args.out}")
    print("\n".join(summary(ds)))
    if args.old:
        print("\n".join(compare_with_old(ds, args.old)))


if __name__ == "__main__":
    main()

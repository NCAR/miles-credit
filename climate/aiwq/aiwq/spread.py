"""Ensemble spread of an AIWQ run: GEFS initial-condition spread vs CESM2 random-perturbation (RP) spread.

From one ``aiwq.rollout`` ensemble (31 GEFS members x 11 copies; copy 1 unperturbed, copies 2-11 RP around it):

* ``spread_curves``: spread vs lead day of daily-mean fields for five member sets - 11 unperturbed GEFS members
  (c00, p01-p10), c00 with its 10 RP copies, the RP spread within each GEFS group averaged over all 31 groups,
  all 31 unperturbed GEFS members, and all 341. Spread is the square root of the area-weighted global mean of
  the ensemble variance (ddof = 1; within-group variances are averaged before the square root).
* ``initial_spread``: the same comparison at the initial time from the IC files and RP files: the spread of the
  31 GEFS parents against the spread of c00's 11 RP copies, per variable (column mean and two levels).

    python -m aiwq.spread --ensemble .../ensembles/20261022_00/ep69_fp32 --init 2026-10-22 \\
        --ic-dir .../ics/gefs.20261022/00 --qtot-range .../training_range_qtot.nc --out-dir .../spread/ep69_fp32
"""

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aiwq.perturb import COPIES, GEFS_MEMBERS, load_rp, member_table, perturb_state, rp_path

GRAVITY = 9.80665
#: daily field -> (label, units, scale to those units)
FIELDS = {
    "Z500_daily": ("Z500", "m", 1.0 / GRAVITY),
    "T850_daily": ("T850", "K", 1.0),
    "TREFHT_daily": ("2-m temperature", "K", 1.0),
    "PRECT_daily": ("Precipitation", "mm/day", 4.0 * 1000.0),  # daily mean of 6-h accumulations (m) -> mm/day
}
UNPERTURBED = [g * COPIES + 1 for g in range(len(GEFS_MEMBERS))]
SETS = {
    "GEFS, 11 unperturbed": UNPERTURBED[:11],
    "RP around c00, 11": list(range(1, COPIES + 1)),
    "RP within group, mean of 31": "groups",
    "GEFS, 31 unperturbed": UNPERTURBED,
    "All 341": "all",
}


def _area_weights(latitude):
    w = np.cos(np.deg2rad(np.asarray(latitude)))[:, None]
    return w / w.mean()


def _rms_spread(variance, weights):
    """sqrt of the area-weighted global mean of a (..., lat, lon) variance field."""
    return np.sqrt((variance * weights).mean(axis=(-2, -1)))


def spread_curves(ens, fields=FIELDS):
    """DataFrame (lead day x [field, set]) of spread for each member set."""
    weights = _area_weights(ens["latitude"].values)
    members = ens["member"].values
    out = {}
    for name, (label, units, scale) in fields.items():
        data = ens[name].transpose("member", "day", "latitude", "longitude").values.astype(np.float64) * scale
        index = {m: i for i, m in enumerate(members)}
        for set_name, chosen in SETS.items():
            if chosen == "all":
                var = data.var(axis=0, ddof=1)
            elif chosen == "groups":
                groups = [[index[g * COPIES + c] for c in range(1, COPIES + 1)] for g in range(len(GEFS_MEMBERS))]
                var = np.mean([data[g].var(axis=0, ddof=1) for g in groups], axis=0)
            else:
                var = data[[index[m] for m in chosen]].var(axis=0, ddof=1)
            out[(f"{label} ({units})", set_name)] = _rms_spread(var, weights)
    days = np.arange(1, ens.sizes["day"] + 1)
    return pd.DataFrame(out, index=pd.Index(days, name="lead day"))


def initial_spread(init, ic_dir, qtot_max, levels=(20, 24)):
    """Initial-time spread of the 31 GEFS parents vs c00's 11 RP copies (column mean and the given levels)."""
    names = ["U", "V", "T", "Qtot", "PS"]
    states = {}
    for gefs in GEFS_MEMBERS:
        with xr.open_dataset(Path(ic_dir) / f"gefs_cam_{gefs}.nc") as ds:
            states[gefs] = {n: ds[n].isel(time=0).values.astype(np.float64) for n in names}
            lat, lev = ds["latitude"].values, ds["level"].values
    weights = _area_weights(lat)
    table = member_table(init)
    rp_members = [
        perturb_state(states["c00"], load_rp(rp_path(init, row.rp_file)) if row.weight else None, row.weight, qtot_max)
        for row in table.loc[1:COPIES].itertuples()
    ]
    rows = []
    for label, ensemble in (("GEFS, 31 parents", [states[g] for g in GEFS_MEMBERS]), ("RP around c00, 11", rp_members)):
        row = {"set": label}
        for n in names:
            stack = np.stack([np.asarray(m[n], dtype=np.float64) for m in ensemble])
            scale = {"Qtot": 1000.0, "PS": 0.01}.get(n, 1.0)  # g/kg, hPa
            spread = _rms_spread(stack.var(axis=0, ddof=1), weights) * scale
            if n == "PS":
                row["PS (hPa)"] = float(spread)
            else:
                unit = {"Qtot": "g/kg", "T": "K"}.get(n, "m/s")
                row[f"{n} column mean ({unit})"] = float(spread.mean())
                for k in levels:
                    row[f"{n} {lev[k]:.0f} hPa ({unit})"] = float(spread[k])
        rows.append(row)
    return pd.DataFrame(rows).set_index("set").T


def plot_curves(curves, path, title):
    """Small multiples, one panel per field; lines in the reference categorical order, each with its own dash."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # reference categorical slots 1-5, fixed order
    dashes = ["-", (0, (5, 2)), (0, (1, 1.5)), (0, (6, 2, 1, 2)), (0, (3, 1, 1, 1, 1, 1))]
    surface, ink, muted, grid = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    fields = list(dict.fromkeys(f for f, _ in curves.columns))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), facecolor=surface, sharex=True)
    for ax, field in zip(axes.flat, fields):
        ax.set_facecolor(surface)
        ax.axvspan(18.5, 32, color="#f0efec", zorder=0)
        ax.text(
            25.25, 0.97, "weeks 3-4", transform=ax.get_xaxis_transform(), ha="center", va="top", color=muted, fontsize=8
        )
        for name, color, dash in zip(SETS, colors, dashes):
            ax.plot(curves.index, curves[(field, name)], color=color, linestyle=dash, linewidth=1.8, label=name)
        ax.set_title(field, color=ink, fontsize=10, loc="left")
        ax.grid(color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=muted, labelsize=8)
        ax.set_ylim(bottom=0)
        ax.set_xlim(1, 32)
    for ax in axes[1]:
        ax.set_xlabel("lead day", color=muted, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("ensemble spread (global RMS)", color=muted, fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=8.5, labelcolor=ink)
    fig.suptitle(title, color=ink, fontsize=11, x=0.06, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path, dpi=150, facecolor=surface)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ensemble", required=True)
    parser.add_argument("--init", required=True)
    parser.add_argument("--ic-dir", required=True)
    parser.add_argument("--qtot-range", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--title", default=None)
    args = parser.parse_args(argv)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ens = xr.open_mfdataset(sorted(glob.glob(str(Path(args.ensemble) / "part_*.zarr"))), engine="zarr")
    ens = ens[list(FIELDS)].load()
    curves = spread_curves(ens)
    curves.to_csv(out / "spread_curves.csv")
    plot_curves(curves, out / "spread_curves.png", args.title or f"Ensemble spread, init {args.init}")
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3g}".format):
        print("Spread vs lead day:")
        print(curves.loc[[1, 3, 7, 14, 21, 25, 28, 32]].T.to_string(), flush=True)
        with xr.open_dataset(args.qtot_range) as rng:
            qtot_max = rng["Qtot_max"].values
        initial = initial_spread(args.init, args.ic_dir, qtot_max)
        initial.to_csv(out / "initial_spread.csv")
        print("\nInitial spread (area-weighted global RMS):")
        print(initial.to_string())


if __name__ == "__main__":
    main()

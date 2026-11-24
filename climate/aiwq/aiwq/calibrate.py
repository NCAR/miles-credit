"""Calibration check: how much would blending each arm's quintile probabilities with climatology change RPSS?

Each product is replaced by ``alpha * p + (1 - alpha) * 0.2`` for a grid of ``alpha`` (1 = as forecast, 0 =
climatology, RPSS 0) and rescored with ``aiwq.score.rpss``. The best ``alpha`` is fitted on the same week it is
scored on, so it is an in-sample upper bound on what a fixed blend would gain, not a calibration to use.

    python -m aiwq.calibrate --init 2026-10-22 --obs-dir .../obs/20261022 --arm ep69=.../products/20261022/ep69_fp32
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aiwq.products import VARIABLES, product_name, week_start
from aiwq.score import load_clim, load_land_sea_mask, load_obs, rpss

ALPHAS = np.round(np.arange(0.0, 1.0001, 0.1), 2)


def blend(forecast, alpha):
    """Shrink quintile probabilities toward the climatological 0.2."""
    return alpha * forecast + (1.0 - alpha) * 0.2


def rpss_vs_alpha(arms, obs_dir, init, week=3, alphas=ALPHAS):
    """Long table: arm, variable, alpha, rpss."""
    lsm = load_land_sea_mask(obs_dir)
    monday = week_start(init, week)
    rows = []
    for variable in VARIABLES:
        obs, clim = load_obs(obs_dir, variable, monday), load_clim(obs_dir, variable, monday)
        for label, directory in arms.items():
            forecast = xr.open_dataarray(Path(directory) / product_name(variable, init, week)).load()
            for alpha in alphas:
                score = rpss(blend(forecast, alpha), obs, clim, variable, lsm)
                rows.append({"arm": label, "variable": variable, "alpha": float(alpha), "rpss": score})
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", required=True)
    parser.add_argument("--obs-dir", required=True)
    parser.add_argument("--arm", action="append", required=True, help="label=product directory (repeatable)")
    parser.add_argument("--week", type=int, default=3)
    parser.add_argument("--csv")
    args = parser.parse_args(argv)
    arms = dict(a.split("=", 1) for a in args.arm)
    table = rpss_vs_alpha(arms, args.obs_dir, args.init, args.week)
    if args.csv:
        table.to_csv(args.csv, index=False)
    wide = table.pivot_table(index="alpha", columns=["variable", "arm"], values="rpss")
    best = table.loc[table.groupby(["variable", "arm"])["rpss"].idxmax()].set_index(["variable", "arm"])
    raw = table[table.alpha == 1.0].set_index(["variable", "arm"])["rpss"]
    best = best.assign(rpss_as_forecast=raw)[["rpss_as_forecast", "alpha", "rpss"]]
    with pd.option_context("display.width", 200, "display.float_format", "{:+.3f}".format):
        print(f"Week {args.week} RPSS vs blend weight alpha (1 = as forecast, 0 = climatology):")
        print(wide.to_string())
        print("\nBest alpha per arm and variable (in-sample):")
        print(best.to_string())


if __name__ == "__main__":
    main()

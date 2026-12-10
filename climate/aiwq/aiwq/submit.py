"""Send one init's AIWQ products to the AI Weather Quest (a clean version of the live ``submit_forecast.py``).

The products (``aiwq.products``) are the weeks 3-4 quintile probabilities of ``tas``, ``pr`` and ``mslp`` on the
1.5 degree grid; AIWQ calls weeks 3 and 4 forecast periods 1 and 2. Compared with the live script, this one:

* checks every file (shape, grid, quintiles, probabilities in [0, 1] summing to 1, no NaN) before sending any,
  so a bad product sends nothing;
* puts latitude in AIWQ's 90..-90 order by its values, not by position;
* skips the AIWQ package's first-edition FTP step, which Casper cannot reach (every upload would wait for the
  connection to time out) and which would send the token unencrypted, and goes straight to ecBox;
* confirms each upload with the package's own check, keeps going after a failed file, and exits 1 if any failed;
* writes a receipt (``SUBMITTED_{team}_{model}.txt``) next to the products.

The upload needs ``AI_WQ_package`` with ECMWF's ``sites-toolkit`` (not on PyPI); the live job's env has both.

    python -m aiwq.submit --init 2026-12-10 --products .../products/20261210/ep69_tf32 [--weeks 3 4] [--dry-run]
"""

import argparse
import contextlib
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aiwq.products import QUINTILES, VARIABLES, product_name

# The team token. Set it in the checkout on glade only; never commit or push it.
TOKEN = "101rjKr5iiyMDCqNKyqsvB2zcZgJKDX8ZgoLfwwjtoGJmQMz6gDNqFcOFOIvHLQ2k8wvzBHvQeSd4wTDbIurQpGlZhb3O68LkLyvwL1BZIx75wX1c5CdfwVe0K7to2cpj5ixweYBNzUZwq"
TEAM = "NSFNCAR"
MODEL = "subCESMulator"

PERIOD = {3: "1", 4: "2"}  # AIWQ forecast periods 1 and 2 are weeks 3 and 4
LATITUDE = np.arange(90.0, -91.0, -1.5)
LONGITUDE = np.arange(0.0, 360.0, 1.5)


class SubmitError(Exception):
    pass


def load_product(path):
    """One product file in AIWQ's layout (quintile, latitude 90..-90, longitude 0..358.5), checked."""
    with xr.open_dataarray(path) as da:
        da = da.load()
    problems = []
    if set(da.dims) != {"quintile", "latitude", "longitude"}:
        raise SubmitError(f"{path}: dims {da.dims}, expected quintile, latitude, longitude")
    da = da.sortby("latitude", ascending=False).transpose("quintile", "latitude", "longitude")
    if da.shape != (5, LATITUDE.size, LONGITUDE.size):
        raise SubmitError(f"{path}: shape {da.shape}, expected (5, {LATITUDE.size}, {LONGITUDE.size})")
    if not np.allclose(da["latitude"], LATITUDE) or not np.allclose(da["longitude"], LONGITUDE):
        problems.append("not on the 1.5 degree AIWQ grid")
    if not np.allclose(da["quintile"], QUINTILES):
        problems.append(f"quintiles {da['quintile'].values.tolist()}, expected {QUINTILES}")
    values = da.values
    if np.isnan(values).any():
        problems.append(f"{int(np.isnan(values).sum())} NaN values")
    elif ((values < -1e-6) | (values > 1 + 1e-6)).any():
        problems.append("probabilities outside [0, 1]")
    elif not np.allclose(values.sum(axis=0), 1.0, atol=1e-3):
        problems.append(f"probabilities sum to {values.sum(axis=0).min():.4f}..{values.sum(axis=0).max():.4f}")
    if problems:
        raise SubmitError(f"{path}: " + "; ".join(problems))
    return da


def _skip_ftp(*args, **kwargs):
    raise RuntimeError("AIWQ's first-edition FTP site is not used")


def send(init, products, weeks=(3, 4), team=TEAM, model=MODEL, token=None, dry_run=False, log=print):
    """Upload the products of ``weeks``; returns the number of files that failed."""
    products = Path(products)
    initdate = f"{pd.Timestamp(init):%Y%m%d}"
    data = {}
    for week in weeks:
        for variable in VARIABLES:
            path = products / product_name(variable, init, week)
            if not path.is_file():
                raise SubmitError(f"missing product {path}")
            data[variable, week] = load_product(path)
    log(f"{len(data)} products checked in {products}")
    if dry_run:
        log(f"Dry run: would send as {team}/{model}:")
        for variable, week in data:
            log(f"  {variable} week {week} (period {PERIOD[week]})")
        return 0
    token = TOKEN if token is None else token
    if not token:
        raise SubmitError("no token: set TOKEN in aiwq/submit.py (in the glade checkout only)")

    from AI_WQ_package import forecast_submission as fs

    fs.update_table_unique_identifies = _skip_ftp  # its callers then use ecBox
    failed, sent = [], []
    # The package writes each file to the working directory before uploading it.
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        for (variable, week), da in data.items():
            period = PERIOD[week]
            try:
                fs.AI_WQ_forecast_submission(da, variable, initdate, period, team, model, token)
                fs.AI_WQ_check_submission(variable, initdate, period, team, model, token)
            except Exception as err:
                message = str(err).replace(token, "<token>")
                log(f"FAILED {variable} week {week}: {type(err).__name__}: {message}")
                failed.append(f"{variable} week {week}")
            else:
                log(f"Sent {variable} week {week} (period {period})")
                sent.append(f"{variable}_{initdate}_p{period}_{team}_{model}.nc")
    receipt = products / f"SUBMITTED_{team}_{model}.txt"
    lines = [f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC  init {initdate}  team {team}  model {model}"]
    lines += [f"  sent    {name}" for name in sent] + [f"  FAILED  {name}" for name in failed]
    with open(receipt, "a") as f:
        f.write("\n".join(lines) + "\n")
    log(f"{len(sent)} sent, {len(failed)} failed; receipt {receipt}")
    return len(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", required=True)
    parser.add_argument("--products", required=True, help="aiwq.products output directory for this init")
    parser.add_argument("--weeks", type=int, nargs="+", default=[3, 4], choices=sorted(PERIOD))
    parser.add_argument("--dry-run", action="store_true", help="check the files; send nothing")
    args = parser.parse_args(argv)
    try:
        failed = send(args.init, args.products, args.weeks, dry_run=args.dry_run)
    except SubmitError as err:
        print(f"aiwq.submit: {err}", file=sys.stderr)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

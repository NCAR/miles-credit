"""Send one init's AIWQ products to the AI Weather Quest (a clean version of the live ``submit_forecast.py``).

The products (``aiwq.products``) are the weeks 3-4 quintile probabilities of ``tas``, ``pr`` and ``mslp`` on the
1.5 degree grid; AIWQ calls weeks 3 and 4 forecast periods 1 and 2. Compared with the live script, this one:

* reads the team token from a private file (``chmod 600``) instead of the source, and never prints it;
* checks every file (shape, grid, quintiles, probabilities in [0, 1] summing to 1, no NaN) before sending any,
  so a bad product sends nothing;
* puts latitude in AIWQ's 90..-90 order by its values, not by position;
* skips the AIWQ package's first-edition FTP step, which Casper cannot reach (every upload would wait for the
  connection to time out) and which would send the token unencrypted, and goes straight to ecBox;
* confirms each upload with the package's own check, keeps going after a failed file, and exits 1 if any failed;
* writes a receipt (``SUBMITTED_{team}_{model}.txt``) next to the products.

The upload needs ``AI_WQ_package`` with ECMWF's ``sites-toolkit`` (not on PyPI); the live job's env has both.

    python -m aiwq.submit check --init 2026-12-10 --team NSFNCAR --model <model> --token-file ~/.aiwq_token
    python -m aiwq.submit send --init 2026-12-10 --products .../products/20261210/ep69_tf32 --weeks 3 4 \\
        --team NSFNCAR --model <model> --token-file ~/.aiwq_token [--dry-run]

``check`` is the pre-flight of ``run_forecast.sh SUBMIT=1``: model name set, submission window open, token file
private and non-empty, upload code importable, and team and model registered and active in AIWQ's public list.
"""

import argparse
import contextlib
import io
import os
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from aiwq.products import QUINTILES, VARIABLES, product_name

REGISTRY_URL = "https://aiweatherquest.ecmwf.int/wp-json/csv/v1/export-teams-with-models"
PERIOD = {3: "1", 4: "2"}  # AIWQ forecast periods 1 and 2 are weeks 3 and 4
LATITUDE = np.arange(90.0, -91.0, -1.5)
LONGITUDE = np.arange(0.0, 360.0, 1.5)
JOB_HOURS = 2.0  # rough time from run_forecast.sh to the upload: ~1 h of jobs plus queue waits


class SubmitError(Exception):
    pass


def _now():
    """UTC now; AIWQ_NOW overrides it to test the checks (the AIWQ package itself checks the real time)."""
    if os.environ.get("AIWQ_NOW"):
        return pd.Timestamp(os.environ["AIWQ_NOW"])
    return pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)


def window(init):
    """AIWQ accepts a forecast from 00 UTC on its init (a Thursday) to 23:59:59 UTC on the Sunday after."""
    init = pd.Timestamp(init).normalize()
    if init.weekday() != 3:
        raise SubmitError(f"{init:%Y-%m-%d} is a {init:%A}; AIWQ inits are Thursdays")
    return init, init + pd.Timedelta(days=4) - pd.Timedelta(seconds=1)


def read_token(path):
    """The token in ``path``, which must be readable by its owner only. Never printed."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise SubmitError(f"no token file {path} (how to make it: climate/aiwq/README.md)")
    if path.stat().st_mode & 0o077:
        raise SubmitError(f"{path} can be read by others; run: chmod 600 {path}")
    token = path.read_text().strip()
    if not token:
        raise SubmitError(f"{path} is empty")
    return token


def registry_status(team, model, url=REGISTRY_URL):
    """``Status`` of ``team``/``model`` in AIWQ's public list of teams and models ('Active' when it can
    submit), or None when that pair is not registered."""
    with urllib.request.urlopen(url, timeout=30) as response:
        df = pd.read_csv(io.BytesIO(response.read()), encoding="utf-8-sig")
    rows = df[(df["Team name"] == team) & (df["Models_model_name"] == model)]
    if rows.empty:
        registered = sorted(df.loc[df["Team name"] == team, "Models_model_name"].dropna())
        raise SubmitError(
            f"model '{model}' is not registered to team '{team}' at AIWQ"
            + (f" (its models: {', '.join(registered)})" if registered else f" (no team '{team}')")
        )
    return rows["Status"].iloc[0]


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


def check(init, team, model, token_file, now=None, check_registry=True):
    """Pre-flight for a run that will submit. Raises SubmitError; returns warnings to print."""
    warnings = []
    if not model:
        raise SubmitError("no AIWQ model name: set AIWQ_MODEL to the registered model to submit as")
    opens, closes = window(init)
    now = _now() if now is None else pd.Timestamp(now)
    if now < opens:
        raise SubmitError(f"AIWQ's window for the {opens:%Y-%m-%d} init opens at {opens:%Y-%m-%d %H:%M} UTC")
    if now > closes:
        raise SubmitError(
            f"AIWQ's window for the {opens:%Y-%m-%d} init closed at {closes:%Y-%m-%d %H:%M} UTC; "
            "run without SUBMIT=1 to make the products only"
        )
    if closes - now < pd.Timedelta(hours=JOB_HOURS):
        warnings.append(f"AIWQ's window closes at {closes:%Y-%m-%d %H:%M} UTC; the jobs may not finish in time")
    read_token(token_file)
    try:
        import AI_WQ_package.forecast_submission  # noqa: F401
    except ImportError as err:
        raise SubmitError(f"cannot import the AIWQ upload code ({err}); set SUBMIT_ENV to an env that can") from err
    if check_registry:
        try:
            status = registry_status(team, model)
        except SubmitError:
            raise
        except Exception as err:  # network: the job checks again before uploading
            warnings.append(f"could not read AIWQ's list of registered models ({err})")
        else:
            if status != "Active":
                raise SubmitError(f"model '{model}' of team '{team}' is '{status}' at AIWQ, not Active")
    return warnings


def _skip_ftp(*args, **kwargs):
    raise RuntimeError("AIWQ's first-edition FTP site is not used")


def send(init, products, weeks, team, model, token_file, dry_run=False, log=print):
    """Upload the products of ``weeks``; returns the number of files that failed."""
    products = Path(products)
    initdate = f"{pd.Timestamp(init):%Y%m%d}"
    opens, closes = window(init)
    data = {}
    for week in weeks:
        for variable in VARIABLES:
            path = products / product_name(variable, init, week)
            if not path.is_file():
                raise SubmitError(f"missing product {path}")
            data[variable, week] = load_product(path)
    log(f"{len(data)} products checked in {products}")
    now = _now()
    if dry_run:
        state = "open" if opens <= now <= closes else "closed"
        log(
            f"Dry run: would send as {team}/{model}; AIWQ's window is {state} ({opens:%Y-%m-%d} to {closes:%Y-%m-%d %H:%M} UTC)"
        )
        for (variable, week), _ in data.items():
            log(f"  {variable} week {week} (period {PERIOD[week]})")
        return 0
    if not opens <= now <= closes:
        raise SubmitError(f"AIWQ's window for {initdate} is {opens:%Y-%m-%d} to {closes:%Y-%m-%d %H:%M} UTC")
    token = read_token(token_file)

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
    lines = [f"{_now():%Y-%m-%d %H:%M:%S} UTC  init {initdate}  team {team}  model {model}"]
    lines += [f"  sent    {name}" for name in sent] + [f"  FAILED  {name}" for name in failed]
    with open(receipt, "a") as f:
        f.write("\n".join(lines) + "\n")
    log(f"{len(sent)} sent, {len(failed)} failed; receipt {receipt}")
    return len(failed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "send"):
        p = sub.add_parser(name)
        p.add_argument("--init", required=True)
        p.add_argument("--team", required=True)
        p.add_argument("--model", default="")
        p.add_argument("--token-file", required=True)
    s = sub.choices["send"]
    s.add_argument("--products", required=True, help="aiwq.products output directory for this init")
    s.add_argument("--weeks", type=int, nargs="+", default=[3, 4], choices=sorted(PERIOD))
    s.add_argument("--dry-run", action="store_true", help="check the files; send nothing")
    args = parser.parse_args(argv)
    try:
        if args.command == "check":
            for warning in check(args.init, args.team, args.model, args.token_file):
                print(f"  WARNING  {warning}")
            print(f"  AIWQ     will submit as {args.team}/{args.model}")
            return 0
        if not args.model:
            raise SubmitError("no --model")
        failed = send(args.init, args.products, args.weeks, args.team, args.model, args.token_file, args.dry_run)
    except SubmitError as err:
        print(f"aiwq.submit: {err}", file=sys.stderr)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

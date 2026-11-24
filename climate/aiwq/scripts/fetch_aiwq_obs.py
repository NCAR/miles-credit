"""Download the official AI Weather Quest verification files for one forecast initialization.

For each forecast week (Mondays after the init) and variable (tas, pr, mslp) it fetches the weekly observation and
the observed 20-year quintile climatology, plus the 1.5 degree land-sea mask, with the AIWQ package's own
download functions. The team credential is asked for at a prompt; it is not stored, logged or echoed.

Run it yourself, in an environment that has the AIWQ package and ECMWF's ``sites-toolkit`` (Kirsten's ``AIWQ2025``
env has both); it only imports the standard library and the AIWQ package:

    module load conda
    conda activate /glade/work/kjmayer/conda-envs/AIWQ2025
    python /glade/work/cbecker/miles-credit-aiwq/climate/aiwq/scripts/fetch_aiwq_obs.py \\
        --init 2026-10-22 --out-dir /glade/derecho/scratch/cbecker/aiwq_gen2/obs/20261022 \\
        --land-sea-mask /glade/work/kjmayer/research/AIWQ_subCESMulator/land_sea_mask_1pt5DEG.nc

The package tries FTP (ftp.ecmwf.int) first and falls back to ECMWF's ecbox, using the credential as an ecbox
token. Casper cannot reach the FTP server (each file would wait for a connection timeout), so FTP is skipped
unless ``--try-ftp``. ecbox needs the team's token (the long credential), not the short FTP password.
``--land-sea-mask FILE`` copies an already-downloaded land-sea mask instead of fetching it (the file is static).

A file that fails (e.g. a week whose observations are not published yet) is reported and skipped; files already in
``--out-dir`` are not fetched again.
"""

import argparse
import getpass
import os
import shutil
import socket
from datetime import datetime, timedelta

VARIABLES = ("tas", "pr", "mslp")
LAND_SEA_MASK = "land_sea_mask_1pt5DEG.nc"


def week_mondays(init, weeks):
    """The Monday starting each forecast week: the first Monday after ``init`` plus 7 (week - 1) days."""
    day = datetime.strptime(init, "%Y-%m-%d")
    days_to_monday = (7 - day.weekday()) % 7 or 7
    return [day + timedelta(days=days_to_monday + 7 * (w - 1)) for w in weeks]


def file_names(variable, date):
    """Local names the package writes for one variable and week (weekly obs, observed 20-year quintiles)."""
    kind = "WEEKLYSUM" if variable == "pr" else "WEEKLYMEAN"
    return f"{variable}_obs_{kind}_{date}.nc", f"{variable}_20yrCLIM_{kind}_quintiles_{date}.nc"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", required=True, help="forecast initialization date, YYYY-MM-DD")
    parser.add_argument("--weeks", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--try-ftp", action="store_true", help="try FTP before ecbox (unreachable from Casper)")
    parser.add_argument("--land-sea-mask", help="copy this local land_sea_mask_1pt5DEG.nc instead of downloading it")
    args = parser.parse_args(argv)

    import ftplib

    from AI_WQ_package import retrieve_evaluation_data as red

    socket.setdefaulttimeout(120)  # no single network call may hang longer than this
    if not args.try_ftp:

        def _no_ftp(*_args, **_kwargs):
            raise ftplib.error_temp("FTP skipped (use --try-ftp to try it)")

        red.ftplib.FTP = _no_ftp  # the package falls back to ecbox on any ftplib error

    os.makedirs(args.out_dir, exist_ok=True)
    failures = []

    def fetch(label, filename, fn, *fn_args, credential):
        if os.path.exists(os.path.join(args.out_dir, filename)):
            print(f"exists  {label}")
            return
        try:
            fn(*fn_args, credential, local_destination=args.out_dir)
            print(f"ok      {label}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures.append(label)
            print(f"FAILED  {label}: {type(exc).__name__}: {exc}")

    if args.land_sea_mask:
        shutil.copyfile(args.land_sea_mask, os.path.join(args.out_dir, LAND_SEA_MASK))
        print(f"copied  land-sea mask from {args.land_sea_mask}")
    password = getpass.getpass("AIWQ team token (not echoed or stored): ").strip()
    print(f"(read {len(password)} characters; a terminal can cut pasted input near 4096)")
    if not args.land_sea_mask:
        fetch("land-sea mask", LAND_SEA_MASK, red.retrieve_land_sea_mask, credential=password)
    for monday in week_mondays(args.init, args.weeks):
        date = monday.strftime("%Y%m%d")
        for variable in VARIABLES:
            obs_name, clim_name = file_names(variable, date)
            fetch(
                f"{variable} weekly obs {date}", obs_name, red.retrieve_weekly_obs, date, variable, credential=password
            )
            fetch(
                f"{variable} 20-yr quintiles {date}",
                clim_name,
                red.retrieve_20yr_quantile_clim,
                date,
                variable,
                credential=password,
            )
    print(
        f"\n{'all files fetched' if not failures else f'{len(failures)} failed: ' + ', '.join(failures)} -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()

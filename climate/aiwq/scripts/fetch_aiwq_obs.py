"""Download the official AI Weather Quest verification files for one forecast initialization.

For each forecast week (Mondays after the init) and variable (tas, pr, mslp) it fetches the weekly observation and
the observed 20-year quintile climatology, plus the 1.5 degree land-sea mask, with the AIWQ package's own
download functions. The team credential is asked for at a prompt; it is not stored, logged or echoed.

Run it yourself, in an environment that has the AIWQ package and ECMWF's ``sites-toolkit`` (Kirsten's ``AIWQ2025``
env has both); it only imports the standard library and the AIWQ package:

    module load conda
    conda activate /glade/work/kjmayer/conda-envs/AIWQ2025
    python /glade/work/cbecker/miles-credit-aiwq/climate/aiwq/scripts/fetch_aiwq_obs.py \\
        --init 2026-10-22 --out-dir /glade/derecho/scratch/cbecker/aiwq_gen2/obs/20261022

A file that fails (e.g. a week whose observations are not published yet) is reported and skipped.
"""

import argparse
import getpass
import os
from datetime import datetime, timedelta

VARIABLES = ("tas", "pr", "mslp")


def week_mondays(init, weeks):
    """The Monday starting each forecast week: the first Monday after ``init`` plus 7 (week - 1) days."""
    day = datetime.strptime(init, "%Y-%m-%d")
    days_to_monday = (7 - day.weekday()) % 7 or 7
    return [day + timedelta(days=days_to_monday + 7 * (w - 1)) for w in weeks]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", required=True, help="forecast initialization date, YYYY-MM-DD")
    parser.add_argument("--weeks", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    from AI_WQ_package import retrieve_evaluation_data as red

    os.makedirs(args.out_dir, exist_ok=True)
    password = getpass.getpass("AIWQ team password (not echoed or stored): ")
    failures = []

    def fetch(label, fn, *fn_args, credential):
        try:
            fn(*fn_args, credential, local_destination=args.out_dir)
            print(f"ok      {label}")
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures.append(label)
            print(f"FAILED  {label}: {type(exc).__name__}: {exc}")

    fetch("land-sea mask", red.retrieve_land_sea_mask, credential=password)
    for monday in week_mondays(args.init, args.weeks):
        date = monday.strftime("%Y%m%d")
        for variable in VARIABLES:
            fetch(f"{variable} weekly obs {date}", red.retrieve_weekly_obs, date, variable, credential=password)
            fetch(
                f"{variable} 20-yr quintiles {date}",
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

"""Download one init's GEFS cold-start tiles from NOAA's public Google Cloud bucket (no login needed).

31 members (c00, p01..p30) x 13 files (``gfs_ctrl.nc``, ``gfs_data.tile1-6.nc``, ``sfc_data.tile1-6.nc``), about
122 GB, into ``{gefs_root}/gefs.YYYYMMDD/00/{member}/``, the layout ``aiwq.ics`` reads (and the live job writes).
Files already there with the right size are skipped, so a rerun resumes. Each file is written as ``.part`` and
renamed when its size matches, so a complete-looking file is never a partial one. NOAA posts the 00Z files at about
03:30-04:00 UTC on the init day and keeps old inits on the bucket.

    python -m aiwq.gefs_download --init 2026-12-10 --gefs-root /glade/derecho/scratch/$USER/aiwq_gen2/gefs
    python -m aiwq.gefs_download --init 2026-12-10 --gefs-root ... --check   # exit 0 when it can be built
"""

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

BUCKET = "gfs-ensemble-forecast-system"
MEMBERS = ["c00"] + [f"p{m:02d}" for m in range(1, 31)]
FILES = ["gfs_ctrl.nc"] + [f"gfs_data.tile{t}.nc" for t in range(1, 7)] + [f"sfc_data.tile{t}.nc" for t in range(1, 7)]
N_FILES = len(MEMBERS) * len(FILES)


class DownloadError(Exception):
    pass


def _fs():
    import gcsfs

    return gcsfs.GCSFileSystem(token="anon")


def remote_base(init):
    return f"{BUCKET}/gefs.{pd.Timestamp(init):%Y%m%d}/00/atmos/init"


def local_dir(gefs_root, init):
    return Path(gefs_root) / f"gefs.{pd.Timestamp(init):%Y%m%d}" / "00"


def local_complete(gefs_root, init):
    """True when all 403 files are present and non-empty."""
    out = local_dir(gefs_root, init)
    return all((out / m / f).is_file() and (out / m / f).stat().st_size > 0 for m in MEMBERS for f in FILES)


def remote_sizes(init, fs):
    """``{(member, file): bytes}`` of the files on the bucket for ``init`` (only the 403 that are needed)."""
    sizes = {}
    for member in MEMBERS:
        try:
            entries = fs.ls(f"{remote_base(init)}/{member}", detail=True)
        except FileNotFoundError:
            continue
        for entry in entries:
            name = entry["name"].rsplit("/", 1)[-1]
            if name in FILES:
                sizes[member, name] = entry["size"]
    return sizes


def download(init, gefs_root, fs=None, log=print):
    """Fetch whatever is missing; raises DownloadError unless all 403 files end up in place."""
    fs = fs or _fs()
    sizes = remote_sizes(init, fs)
    if len(sizes) < N_FILES:
        raise DownloadError(f"{len(sizes)} of {N_FILES} GEFS files for {pd.Timestamp(init):%Y-%m-%d} are on the bucket")
    out = local_dir(gefs_root, init)
    start, fetched = time.time(), 0
    for member in MEMBERS:
        target = out / member
        todo = [f for f in FILES if not ((target / f).is_file() and (target / f).stat().st_size == sizes[member, f])]
        if not todo:
            continue
        target.mkdir(parents=True, exist_ok=True)
        parts = [target / f"{f}.part" for f in todo]
        fs.get([f"{remote_base(init)}/{member}/{f}" for f in todo], [str(p) for p in parts])  # concurrent
        for name, part in zip(todo, parts):
            if part.stat().st_size != sizes[member, name]:
                raise DownloadError(f"{part}: {part.stat().st_size} bytes, expected {sizes[member, name]}")
            part.replace(target / name)
            fetched += sizes[member, name]
        log(f"{member}: {len(todo)} files")
    if not local_complete(gefs_root, init):
        raise DownloadError(f"{out} is still incomplete")
    minutes = (time.time() - start) / 60
    log(f"Downloaded {fetched / 1e9:.1f} GB in {minutes:.1f} min; {out} complete")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", required=True)
    parser.add_argument("--gefs-root", required=True)
    parser.add_argument("--check", action="store_true", help="exit 0 when the files are here or all on the bucket")
    args = parser.parse_args(argv)
    try:
        if args.check:
            if local_complete(args.gefs_root, args.init):
                print(f"GEFS {args.init}: complete in {local_dir(args.gefs_root, args.init)}")
                return 0
            n = len(remote_sizes(args.init, _fs()))
            print(f"GEFS {args.init}: {n} of {N_FILES} files on the bucket")
            return 0 if n == N_FILES else 1
        download(args.init, args.gefs_root)
    except DownloadError as err:
        print(f"aiwq.gefs_download: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

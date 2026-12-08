#!/bin/bash
# One command for a full gen2 AIWQ forecast on Casper. Run it on a Casper login node:
#
#   climate/aiwq/pbs/run_forecast.sh 2026-10-22             # released CAMulator (epoch 69)
#   climate/aiwq/pbs/run_forecast.sh 2026-10-22 ep88        # the live pipeline's checkpoint
#   DRY_RUN=1 climate/aiwq/pbs/run_forecast.sh 2026-10-22   # run the checks, print the qsub commands, submit nothing
#   SUBMIT=1 climate/aiwq/pbs/run_forecast.sh 2026-12-10   # and send the products to AIWQ
#
# It checks the inputs, then submits PBS jobs, each waiting for the one before to succeed:
#   0. download_gefs.pbs  only when $GEFS_ROOT lacks this init: its GEFS tiles from NOAA's bucket (CPU, ~122 GB)
#   1. build_ics.pbs  the 31 GEFS initial conditions and the forcing (CPU, ~2 min)
#   2. ensemble.pbs   341 members x 32 days, a job array with one GPU per task (~40 min on 8 V100s)
#   3. products.pbs   weeks 3-4 quintile probabilities on the 1.5 degree grid (CPU, ~4 min)
#   4. submit.pbs     only with SUBMIT=1: sends the products to the AI Weather Quest (CPU, ~2 min)
# Without SUBMIT=1 nothing is sent to AIWQ.
#
# Settings, as environment variables [default]:
#   CONDA_ENV  env with credit, aiwq and camulator_gen2 [the active conda env]
#   W          where ICs, forcing, ensembles, products and logs go [/glade/derecho/scratch/$USER/aiwq_gen2]
#   ACCOUNT    PBS project [$PBS_ACCOUNT, else NAML0001]
#   QUEUE      PBS queue [casper]; casper@casper-pbs from NCAR's cron server (see pbs/cron_forecast.sh)
#   NOTIFY_EMAIL  if set, PBS emails this address when a job aborts []
#   NTASK      GPUs for the ensemble, at least 2 [8]
#   GPU_TYPE   [v100]
#   TF32       on|off [on]; V100s have no TF32, so it changes nothing there
#   BATCH      members per GPU batch [8]
#   TAG        output sub-directory of the ensemble and products [{model}_tf32, or {model}_fp32 with TF32=off]
#   CONFIG     model config [climate/aiwq/configs/aiwq_{model}.yml]
#   WEEKS      product weeks ["3 4"]; "auto" makes the ones the thresholds file covers, warning about the rest
#   SUBMIT     1 sends the products to AIWQ [0] (team, model and token: aiwq/submit.py; SUBMIT_ENV: pbs/paths.sh)
#   Input paths (QTOT_RANGE, GEFS_ROOT, LIVE_ROOT, CESM_TEMPLATE, STATICS, THRESHOLDS): see pbs/paths.sh.
# The code that runs is the checkout holding this script, also when CONDA_ENV is someone else's env.

set -euo pipefail

usage() {
    sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//'
    exit "${1:-0}"
}
die() {
    echo "run_forecast: $*" >&2
    exit 1
}

case "${1:-}" in -h | --help) usage 0 ;; esac
[ $# -ge 1 ] && [ $# -le 2 ] || usage 1
MODEL=${2:-ep69}
case "$MODEL" in ep69 | ep88) ;; *) die "the model is ep69 or ep88, not '$MODEL'" ;; esac
date -d "$1" >/dev/null 2>&1 || die "not a date: $1"
INIT=$(date -d "$1" +%Y-%m-%d)
DAY=$(date -d "$INIT" +%Y%m%d)

CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
CONDA_ENV=${CONDA_ENV:-${CONDA_PREFIX:-}}
source "$CODE/climate/aiwq/pbs/paths.sh"
ACCOUNT=${ACCOUNT:-${PBS_ACCOUNT:-NAML0001}}
QUEUE=${QUEUE:-casper}
NOTIFY_EMAIL=${NOTIFY_EMAIL:-} # not MAIL: login shells set that to the mailbox path
NTASK=${NTASK:-8}
GPU_TYPE=${GPU_TYPE:-v100}
TF32=${TF32:-on}
BATCH=${BATCH:-8}
TAG=${TAG:-${MODEL}_$([ "$TF32" = on ] && echo tf32 || echo fp32)}
CONFIG=${CONFIG:-climate/aiwq/configs/aiwq_${MODEL}.yml}
DRY_RUN=${DRY_RUN:-0}
SUBMIT=${SUBMIT:-0}
PY=$CONDA_ENV/bin/python
export PYTHONPATH="$CODE:$CODE/climate/aiwq:$CODE/climate/camulator_gen2${PYTHONPATH:+:$PYTHONPATH}"
cd "$CODE"

echo "AIWQ gen2 forecast: init $INIT, model $MODEL, output tag $TAG"
echo "  code     $CODE (commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "  env      $CONDA_ENV"
echo "  output   $W"
echo "  PBS      queue $QUEUE, project $ACCOUNT, $NTASK x $GPU_TYPE"
echo "  config   $CONFIG"

# Checks: everything the jobs read, so a mistake shows up here instead of after a queue wait.
case "$NTASK" in '' | *[!0-9]*) die "NTASK must be a number, not '$NTASK'" ;; esac
[ "$NTASK" -ge 2 ] || die "NTASK must be at least 2 (a PBS job array needs two tasks)"
case "$TF32" in on | off) ;; *) die "TF32 is on or off, not '$TF32'" ;; esac
case "$SUBMIT" in 0 | 1) ;; *) die "SUBMIT is 0 or 1, not '$SUBMIT'" ;; esac
[ -x "$PY" ] || die "no python in CONDA_ENV='$CONDA_ENV': activate your env first or set CONDA_ENV"
"$PY" -c "import credit, aiwq, camulator_gen2" 2>/dev/null ||
    die "$CONDA_ENV cannot import credit, aiwq and camulator_gen2 (setup: climate/aiwq/README.md)"
[ -f "$CONFIG" ] || die "no config $CONFIG"
[ -r "$QTOT_RANGE" ] || die "cannot read QTOT_RANGE=$QTOT_RANGE"

GEFS_DIR=$GEFS_ROOT/gefs.$DAY/00
have=0
for m in c00 $(seq -f 'p%02g' 1 30); do
    for f in gfs_ctrl.nc gfs_data.tile{1..6}.nc sfc_data.tile{1..6}.nc; do
        [ -s "$GEFS_DIR/$m/$f" ] && have=$((have + 1))
    done
done
if [ "$have" -eq 403 ]; then
    DOWNLOAD=0
    echo "  GEFS     $GEFS_DIR"
else
    DOWNLOAD=1
    msg=$("$PY" -m aiwq.gefs_download --init "$INIT" --gefs-root "$GEFS_ROOT" --check 2>&1) ||
        die "$msg; NOAA posts them at about 04 UTC on the init day"
    parent=$GEFS_ROOT
    while [ ! -e "$parent" ]; do parent=$(dirname "$parent"); done
    [ -w "$parent" ] || die "GEFS_ROOT=$GEFS_ROOT has $have of 403 files for $INIT and is not writable for the download"
    echo "  GEFS     downloaded first into $GEFS_DIR ($have of 403 files there now)"
fi

[ ! -e "$W/ensembles/${DAY}_00/$TAG" ] ||
    die "$W/ensembles/${DAY}_00/$TAG already exists: move it away or choose another TAG"

# Checkpoint, scalers, statics and the quintile thresholds for the requested weeks. The last line it prints is
# WEEKS=<the weeks to make>.
CHECK=$("$PY" - "$CONFIG" "$INIT" "$WEEKS" "$THRESHOLDS" <<'PY'
import os
import sys

import pandas as pd
import xarray as xr
import yaml

from aiwq.products import week_start

config, init, weeks, thresholds = sys.argv[1], pd.Timestamp(sys.argv[2]), sys.argv[3], sys.argv[4]
auto = weeks == "auto"
weeks = [3, 4] if auto else [int(w) for w in weeks.split()]
with open(config) as f:
    conf = yaml.safe_load(f)


def paths(node, key=""):
    if isinstance(node, dict):
        for k, v in node.items():
            yield from paths(v, k)
    elif isinstance(node, list):
        for v in node:
            yield from paths(v, key)
    elif isinstance(node, str) and node.startswith("/") and (key.endswith("_path") or key == "save_loc_physics"):
        yield node


checkpoint = os.path.join(os.path.expandvars(conf["save_loc"]), "checkpoint.pt")
unreadable = [p for p in [checkpoint, *sorted(set(paths(conf)))] if not os.access(p, os.R_OK)]
if unreadable:
    sys.exit("run_forecast: cannot read " + ", ".join(unreadable))
print(f"  weights  {os.path.realpath(checkpoint)}")
try:
    with xr.open_dataset(thresholds) as cut:
        times = pd.DatetimeIndex(cut.indexes["time"])
except OSError as err:
    sys.exit(f"run_forecast: cannot read the quintile thresholds {thresholds}: {err}")
covered = [w for w in weeks if week_start(init, w) in times]
missing = [f"week {w} ({week_start(init, w):%Y-%m-%d})" for w in weeks if w not in covered]
if missing and not (auto and covered):
    sys.exit(
        f"run_forecast: the quintile thresholds end on {times[-1]:%Y-%m-%d}, so there are none for "
        f"{', '.join(missing)}. Set WEEKS to the weeks they cover (e.g. WEEKS=3)."
    )
if missing:
    print(f"  WARNING  the quintile thresholds end on {times[-1]:%Y-%m-%d}: no products for {', '.join(missing)}")
print("WEEKS=" + " ".join(str(w) for w in covered))
PY
) || exit 1
grep -v '^WEEKS=' <<<"$CHECK" || true
WEEKS=$(sed -n 's/^WEEKS=//p' <<<"$CHECK")
echo "  weeks    $WEEKS"
echo "  AIWQ     $([ "$SUBMIT" = 1 ] && echo "sent by a fourth job" || echo "not sent (SUBMIT=1 sends it)")"

VARS="CODE=$CODE,CONDA_ENV=$CONDA_ENV,W=$W,QTOT_RANGE=$QTOT_RANGE,GEFS_ROOT=$GEFS_ROOT,LIVE_ROOT=$LIVE_ROOT"
VARS+=",CESM_TEMPLATE=$CESM_TEMPLATE,STATICS=$STATICS,THRESHOLDS=$THRESHOLDS,INIT=$INIT"
for value in "$CODE" "$CONDA_ENV" "$W" "$QTOT_RANGE" "$GEFS_ROOT" "$LIVE_ROOT" "$CESM_TEMPLATE" "$STATICS" \
    "$THRESHOLDS" "$TAG" "$CONFIG" "$SUBMIT_ENV"; do
    case "$value" in *,*) die "qsub -v cannot pass a value with a comma: $value" ;; esac
done

if [ "$DRY_RUN" = 1 ]; then
    parent=$W
    while [ ! -e "$parent" ]; do parent=$(dirname "$parent"); done
    [ -w "$parent" ] || die "cannot create $W"
else
    mkdir -p "$W/logs" || die "cannot create $W/logs"
fi

submitted=()
submit() { # submit <dry-run placeholder> <qsub arguments...>; prints the job id
    local placeholder=$1
    shift
    if [ "$DRY_RUN" = 1 ]; then
        {
            printf 'qsub'
            printf ' %q' "$@"
            printf '\n\n'
        } >&2
        echo "$placeholder"
    else
        qsub "$@" || die "qsub failed${submitted[*]:+; already submitted (qdel them): ${submitted[*]}}"
    fi
}

[ "$DRY_RUN" = 1 ] && echo -e "\nDry run, nothing submitted. The commands:\n"
COMMON=(-q "$QUEUE" -A "$ACCOUNT" -o "$W/logs/")
[ -z "$NOTIFY_EMAIL" ] || COMMON+=(-m a -M "$NOTIFY_EMAIL")
J0=
DEP=()
if [ "$DOWNLOAD" = 1 ]; then
    J0=$(submit GEFS_JOB "${COMMON[@]}" -v "$VARS" climate/aiwq/pbs/download_gefs.pbs)
    submitted+=("$J0")
    DEP=(-W "depend=afterok:$J0")
fi
J1=$(submit ICS_JOB "${COMMON[@]}" ${DEP[@]+"${DEP[@]}"} -v "$VARS" climate/aiwq/pbs/build_ics.pbs)
submitted+=("$J1")
J2=$(submit ENSEMBLE_JOB "${COMMON[@]}" -J "0-$((NTASK - 1))" \
    -l "select=1:ncpus=8:ngpus=1:mem=64GB:gpu_type=$GPU_TYPE" -W "depend=afterok:$J1" \
    -v "$VARS,MODEL=$MODEL,NTASK=$NTASK,TF32=$TF32,BATCH=$BATCH,TAG=$TAG,CONFIG=$CONFIG" \
    climate/aiwq/pbs/ensemble.pbs)
submitted+=("$J2")
J3=$(submit PRODUCTS_JOB "${COMMON[@]}" -W "depend=afterok:$J2" -v "$VARS,TAG=$TAG,WEEKS=${WEEKS// /:}" \
    climate/aiwq/pbs/products.pbs)
submitted+=("$J3")
J4=
if [ "$SUBMIT" = 1 ]; then
    J4=$(submit SUBMIT_JOB "${COMMON[@]}" -W "depend=afterok:$J3" \
        -v "$VARS,TAG=$TAG,WEEKS=${WEEKS// /:},SUBMIT_ENV=$SUBMIT_ENV" \
        climate/aiwq/pbs/submit.pbs)
fi

[ "$DRY_RUN" = 1 ] && exit 0
cat <<EOF

Submitted (each job starts only if the one before it succeeds):
${J0:+  $J0  GEFS download  (~122 GB)
}  $J1  initial conditions and forcing  (~2 min)
  $J2  ensemble on $NTASK x $GPU_TYPE  (~40 min on 8 V100s)
  $J3  products  (~4 min)
${J4:+  $J4  send to AIWQ  (~2 min)
}Watch:     qstat -u $USER
Logs:      $W/logs/
Ensemble:  $W/ensembles/${DAY}_00/$TAG/
Products:  $W/products/$DAY/$TAG/
EOF

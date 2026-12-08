#!/bin/bash -l
# Weekly cron driver: submits run_forecast.sh once for this week's Thursday 00Z init, as soon as the live AIWQ
# job's GEFS download for that init is complete. Meant for NCAR's cron server (cron.hpc.ucar.edu; Casper login
# nodes do not allow crontab), with a crontab line such as
#
#   15 * * * 4,5 /glade/work/cbecker/miles-credit-aiwq/climate/aiwq/pbs/cron_forecast.sh >> /glade/derecho/scratch/cbecker/aiwq_gen2/logs/cron.log 2>&1
#
# (quarter past every hour on Thursdays and Fridays). Each call:
#   1. does nothing if this init and model were already handled (a marker file in $W/cron/);
#   2. exits and waits for the next call until all 31 GEFS members have their 13 files and the download has
#      stopped growing (no file newer than SETTLE_MIN minutes, and the same total size a minute apart);
#   3. runs run_forecast.sh with SUBMIT=1, so the last job sends the products to AIWQ, then writes its output to
#      $W/cron/{YYYYmmdd}_{model}.done, or .failed if it refused to submit (for example AIWQ_MODEL unset, or no
#      token file). An init is submitted at most once; delete the marker to let it try again.
#
#   cron_forecast.sh [INIT]    INIT defaults to the most recent Thursday (UTC)
#
# Settings, as environment variables (set them in the crontab line) [default]:
#   MODEL       ep69 or ep88 [ep69]
#   QUEUE       [casper@casper-pbs], the form that reaches Casper's PBS server from the cron server
#   WEEKS       [auto]: the product weeks the quintile thresholds cover
#   SUBMIT      [1]: send the products to AIWQ; SUBMIT=0 only makes them
#   AIWQ_MODEL  the registered model name to submit as (no default; required with SUBMIT=1). AIWQ_TEAM,
#               AIWQ_TOKEN_FILE and SUBMIT_ENV: see pbs/paths.sh.
#   SETTLE_MIN  minutes the GEFS download must be quiet [30]
#   DRY_RUN=1   run the checks and print the qsub commands; writes no marker
#   and everything run_forecast.sh takes (W, ACCOUNT, NOTIFY_EMAIL, NTASK, GPU_TYPE, TF32, CONDA_ENV, ...).
# Scoring stays manual.

set -uo pipefail

CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd) || exit 1
export WEEKS=${WEEKS:-auto} # before paths.sh, which defaults it to "3 4"
source "$CODE/climate/aiwq/pbs/paths.sh"
# Pin the env and output dir: a login profile that activates conda base must not change them.
export CONDA_ENV W
MODEL=${MODEL:-ep69}
export QUEUE=${QUEUE:-casper@casper-pbs}
export SUBMIT=${SUBMIT:-1}
SETTLE_MIN=${SETTLE_MIN:-30}
DRY_RUN=${DRY_RUN:-0}

log() { echo "$(date -u +%FT%TZ) $*"; }

if [ $# -ge 1 ]; then
    INIT=$(date -u -d "$1" +%F) || exit 1
else
    INIT=$(date -u -d "today - $((($(date -u +%u) + 3) % 7)) days" +%F) # %u: Monday 1 .. Sunday 7; Thursday 4
fi
DAY=$(date -u -d "$INIT" +%Y%m%d)
MARK=$W/cron/${DAY}_${MODEL}
[ -e "$MARK.done" ] || [ -e "$MARK.failed" ] && exit 0

mkdir -p "$W/cron" || {
    log "cannot create $W/cron"
    exit 1
}
LOCK=$W/cron/.lock
if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +180 2>/dev/null)" ]; then
    log "removing a lock older than 3 h: $LOCK"
    rmdir "$LOCK"
fi
mkdir "$LOCK" 2>/dev/null || exit 0 # another call is running
trap 'rmdir "$LOCK"' EXIT

GEFS=$GEFS_ROOT/gefs.$DAY/00
FILES=(gfs_ctrl.nc gfs_data.tile{1..6}.nc sfc_data.tile{1..6}.nc)
total_bytes() { ls -ln "$GEFS"/*/ 2>/dev/null | awk '$1 ~ /^-/ {s += $5} END {print s + 0}'; }
have=0
for m in c00 $(seq -f 'p%02g' 1 30); do
    for f in "${FILES[@]}"; do
        [ -s "$GEFS/$m/$f" ] && have=$((have + 1))
    done
done
if [ "$have" -lt $((31 * ${#FILES[@]})) ]; then
    log "init $INIT: GEFS download incomplete ($have of $((31 * ${#FILES[@]})) files in $GEFS); next call tries again"
    exit 0
fi
if [ -n "$(find "$GEFS" -type f -mmin -"$SETTLE_MIN" -print -quit)" ]; then
    log "init $INIT: GEFS files changed in the last $SETTLE_MIN min; next call tries again"
    exit 0
fi
size=$(total_bytes)
sleep "${SIZE_WAIT:-60}"
if [ "$(total_bytes)" != "$size" ]; then
    log "init $INIT: GEFS download still growing; next call tries again"
    exit 0
fi

log "init $INIT: GEFS download complete; running run_forecast.sh $INIT $MODEL"
out=$("$CODE/climate/aiwq/pbs/run_forecast.sh" "$INIT" "$MODEL" 2>&1)
status=$?
sed 's/^/    /' <<<"$out"
if [ "$DRY_RUN" = 1 ]; then
    log "init $INIT: dry run (exit $status), no marker written"
elif [ $status -eq 0 ]; then
    echo "$out" >"$MARK.done"
    log "init $INIT: submitted; record in $MARK.done"
else
    echo "$out" >"$MARK.failed"
    log "init $INIT: FAILED (exit $status); record in $MARK.failed. Delete it to let the next call try again."
fi
exit $status

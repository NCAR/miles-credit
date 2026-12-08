#!/bin/bash -l
# Weekly cron driver: submits run_forecast.sh once for this week's Thursday 00Z init, as soon as that init's GEFS
# tiles are all on NOAA's bucket (about 04 UTC; run_forecast.sh then queues their download first, unless GEFS_ROOT
# already has them). Meant for NCAR's cron server (cron.hpc.ucar.edu; Casper login
# nodes do not allow crontab), with a crontab line such as
#
#   15 * * * 4,5 /glade/work/cbecker/miles-credit-aiwq/climate/aiwq/pbs/cron_forecast.sh >> /glade/derecho/scratch/cbecker/aiwq_gen2/logs/cron.log 2>&1
#
# (quarter past every hour on Thursdays and Fridays). Each call:
#   1. does nothing if this init and model were already handled (a marker file in $W/cron/);
#   2. exits and waits for the next call until all 31 GEFS members' 13 files are on the bucket (or in GEFS_ROOT);
#   3. runs run_forecast.sh with SUBMIT=1, so the last job sends the products to AIWQ, then writes its output to
#      $W/cron/{YYYYmmdd}_{model}.done, or .failed if it refused to submit. An init is submitted at most once;
#      delete the marker to let it try again.
#
#   cron_forecast.sh [INIT]    INIT defaults to the most recent Thursday (UTC)
#
# Settings, as environment variables (set them in the crontab line) [default]:
#   MODEL       ep69 or ep88 [ep69]
#   QUEUE       [casper@casper-pbs], the form that reaches Casper's PBS server from the cron server
#   WEEKS       [auto]: the product weeks the quintile thresholds cover
#   SUBMIT      [1]: send the products to AIWQ; SUBMIT=0 only makes them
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

if ! gefs=$(PYTHONPATH="$CODE/climate/aiwq${PYTHONPATH:+:$PYTHONPATH}" "$CONDA_ENV/bin/python" -m aiwq.gefs_download \
    --init "$INIT" --gefs-root "$GEFS_ROOT" --check 2>&1); then
    log "init $INIT: ${gefs//$'\n'/ }; next call tries again"
    exit 0
fi

log "init $INIT: $gefs; running run_forecast.sh $INIT $MODEL"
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

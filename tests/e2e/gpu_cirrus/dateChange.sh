#!/bin/bash
# Print the init time (YYYY-MM-DDTHH) of the most recent 6-hourly GFS cycle whose initial
# conditions are available on NOMADS, for `credit realtime --init-time`.
#
# Run it when the forecast runs (it changes no files), so the init time follows the clock
# rather than whatever was committed:
#   INIT_TIME=$(bash tests/e2e/gpu_cirrus/dateChange.sh)
#
# credit realtime builds the GFS init from the GDAS atm/sfc f000 files on NOMADS
# (credit/nwp.py: _build_file_path), which are posted several hours after the cycle time, so
# the current cycle is often not ready yet: step back one cycle at a time until both files exist.
#
# Progress goes to stderr; only the init time goes to stdout. Requires GNU date and curl.

BASE_URL="https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod"
MAX_CYCLES_BACK=4   # 24h

now=$(date -u +%s)
latest=$(( now / 21600 * 21600 ))   # start of the current 6h cycle (00/06/12/18 UTC)

for (( back = 0; back <= MAX_CYCLES_BACK; back++ )); do
  cycle=$(( latest - back * 21600 ))
  ymd=$(date -u -d "@${cycle}" +%Y%m%d)
  hh=$(date -u -d "@${cycle}" +%H)
  dir="${BASE_URL}/gdas.${ymd}/${hh}/atmos"

  if curl -sfI -o /dev/null "${dir}/gdas.t${hh}z.atmf000.nc" \
     && curl -sfI -o /dev/null "${dir}/gdas.t${hh}z.sfcf000.nc"; then
    echo "GFS cycle ${ymd} ${hh}Z is available on NOMADS" >&2
    date -u -d "@${cycle}" +%Y-%m-%dT%H
    exit 0
  fi
  echo "GFS cycle ${ymd} ${hh}Z not available yet, trying the previous cycle" >&2
done

echo "Error: no GFS cycle available on NOMADS in the last $(( MAX_CYCLES_BACK * 6 ))h" >&2
exit 1

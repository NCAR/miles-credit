# Shared setup for the production jobs (build_ics, ensemble, products and submit .pbs). Sourced, not run.
# The caller sets INIT and CODE (the checkout to run) first. Paths and their overrides: pbs/paths.sh.

source "$CODE/climate/aiwq/pbs/paths.sh"
module load conda
conda activate "$CONDA_ENV"
cd "$CODE"
# Run this checkout even when the env's editable installs point at another one (e.g. someone else's env).
export PYTHONPATH="$CODE:$CODE/climate/aiwq:$CODE/climate/camulator_gen2${PYTHONPATH:+:$PYTHONPATH}"
DAY=$(date -d "$INIT" +%Y%m%d)

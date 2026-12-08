# Default paths for the production jobs (via pbs/setup.sh) and pbs/run_forecast.sh. Sourced, not run.
# Each one can be overridden by setting it first: `qsub -v NAME=value,...` for a job, the environment for
# run_forecast.sh (which passes them all on to the jobs).

CONDA_ENV=${CONDA_ENV:-/glade/work/cbecker/conda-envs/credit-aiwq}
W=${W:-/glade/derecho/scratch/${USER:-$(id -un)}/aiwq_gen2}  # ICs, forcing, ensembles, products, logs
# GEFS tiles: downloaded here by download_gefs.pbs when missing. The live job's copy, while it runs:
# /glade/derecho/scratch/kjmayer/CREDIT_runs/AIWQ_init/GEFS
GEFS_ROOT=${GEFS_ROOT:-$W/gefs}

# Inputs, read only
QTOT_RANGE=${QTOT_RANGE:-/glade/derecho/scratch/cbecker/aiwq_gen2/training_ranges/training_range_qtot.nc}
LIVE_ROOT=${LIVE_ROOT:-/glade/derecho/scratch/kjmayer/CREDIT_runs/AIWQ_init}
# quoted: an unquoted } inside ${...:-...} would end the default at "{year"
CESM_TEMPLATE=${CESM_TEMPLATE:-"/glade/derecho/scratch/kjmayer/CREDIT_runs/S2Socnlndatm_MLdata/b.e21.CREDIT_climate_branch_allvars_{year}.zarr"}
STATICS=${STATICS:-/glade/campaign/cisl/aiml/wchapman/MLWPS/STAGING/b.e21.CREDIT_climate.statics_1.0deg_32levs_latlon_F32_hyai_fixed.nc}
THRESHOLDS=${THRESHOLDS:-/glade/work/jaye/aiwq/aiwq.20yr.quintiles.weekly.nc}  # CESM 20-yr quintiles, ends 2026-12-31

# env for submit.pbs: AI_WQ_package plus ECMWF's sites-toolkit (not on PyPI), here the live job's env, read only
SUBMIT_ENV=${SUBMIT_ENV:-/glade/work/kjmayer/conda-envs/AIWQ2025}

# Product weeks. qsub -v cannot carry a space safely, so run_forecast.sh passes "3:4".
WEEKS=${WEEKS:-3 4}
WEEKS=${WEEKS//:/ }

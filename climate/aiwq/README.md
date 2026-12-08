# aiwq: AI Weather Quest pipeline for CAMulator (gen2)

Research port of the weekly AI Weather Quest (AIWQ) submission pipeline to CREDIT gen2 and the released
CAMulator (epoch 69). It lives on the unmerged `aiwq-gen2` branch and is not part of the `miles-credit` wheel.

```bash
pip install -e .                      # miles-credit (repository root)
pip install -e climate/camulator_gen2  # released-CAMulator custom objects
pip install -e climate/aiwq
```

Status, audit findings, decisions and data paths: [AIWQ_GEN2_STATUS.md](AIWQ_GEN2_STATUS.md).
It holds no credentials: the AIWQ team token is set by hand in the glade checkout only (see "Sending to AIWQ").

## Running a forecast on Casper

From the root of your checkout, on a Casper login node, with a suitable conda env active (see below):

```bash
DRY_RUN=1 climate/aiwq/pbs/run_forecast.sh 2026-12-03   # checks only; prints the qsub commands
climate/aiwq/pbs/run_forecast.sh 2026-12-03             # released CAMulator (epoch 69)
climate/aiwq/pbs/run_forecast.sh 2026-12-03 ep88        # the live pipeline's checkpoint
SUBMIT=1 climate/aiwq/pbs/run_forecast.sh 2026-12-10   # and send the products to AIWQ
```

The script checks every input first, then submits the PBS jobs below, each starting only if the one before it
succeeded:

| Job | Does | Time |
|---|---|---|
| `pbs/download_gefs.pbs` | only when `$GEFS_ROOT` lacks the init: its GEFS tiles from NOAA's public bucket (~122 GB) | not yet measured, CPU |
| `pbs/build_ics.pbs` | 31 GEFS initial conditions on the CAM grid, and the forcing | ~2 min, CPU |
| `pbs/ensemble.pbs` | 341 members x 32 days, a job array with one GPU per task | ~40 min on 8 V100s |
| `pbs/products.pbs` | weeks 3-4 quintile probabilities on the 1.5 degree grid | ~4 min, CPU |
| `pbs/submit.pbs` | only with `SUBMIT=1`: sends the products to AIWQ | ~2 min, CPU |

Everything is written under `$W` (default `/glade/derecho/scratch/$USER/aiwq_gen2`): `gefs/`, `ics/`, `forcing/`,
`ensembles/{YYYYmmdd}_00/{tag}/`, `products/{YYYYmmdd}/{tag}/` and `logs/`. `run_forecast.sh --help` lists the settings
(project `ACCOUNT`, `NTASK`, `GPU_TYPE`, `TF32`, `TAG`, `WEEKS`, `SUBMIT`, ...); input paths are in `pbs/paths.sh`.
Without `SUBMIT=1` nothing is sent to AIWQ.

Limits:
- The GEFS tiles come from NOAA's public bucket (`gs://gfs-ensemble-forecast-system`, no login), which posts each
  00Z init at about 04 UTC and keeps old inits. Before then the script stops with "0 of 403 files on the bucket". To
  use the live job's copy instead, set `GEFS_ROOT=/glade/derecho/scratch/kjmayer/CREDIT_runs/AIWQ_init/GEFS`.
- The quintile thresholds (`THRESHOLDS`: the 20th-80th percentile cut-offs of weekly tas, pr and mslp in a 20-year
  CESM climatology, which turn the ensemble into AIWQ's five probabilities) cover 2025-08-01 to 2026-12-31. A week
  outside that uses the same calendar day of the nearest covered year (`aiwq.products.threshold_date`; year-to-year
  changes are about 4% of a category's width), and `run_forecast.sh` prints a NOTE when it does. The CESM years needed
  to compute proper 2027 thresholds are purged from scratch.
- The model weights, Qtot clip ranges and thresholds are read from other users' directories (see `pbs/paths.sh` and
  `save_loc` in `configs/`). Some are on scratch and can be purged.

### Sending to AIWQ

`SUBMIT=1` adds `pbs/submit.pbs`, which runs `python -m aiwq.submit`, a cleaned-up version of the live
`submit_forecast.py`. It submits as `NSFNCAR` / `subCESMulator`, the live job's model name, which gen2 replaces. It
checks all the product files (grid, quintiles, probabilities summing to 1, no NaN) before sending any, uploads each to
AIWQ's ecBox with the `AI_WQ_package` functions, confirms each upload, and appends what it sent to
`products/{YYYYmmdd}/{tag}/SUBMITTED_NSFNCAR_subCESMulator.txt`. Week 3 is AIWQ's period 1, week 4 period 2.

The team token is not in the repository: set `TOKEN` at the top of `aiwq/submit.py` in the checkout the jobs run
(on glade), and never commit or push that edit. Without it the submit job stops with "no token".

The upload code needs ECMWF's `sites-toolkit`, which is not on PyPI, so `submit.pbs` runs in `SUBMIT_ENV`, by default
the live job's env (`/glade/work/kjmayer/conda-envs/AIWQ2025`, used read only).

### Every week, by cron

Casper's login nodes don't allow `crontab`; NCAR runs cron jobs on `cron.hpc.ucar.edu` (`ssh` there, Duo, then
`crontab -e`). One line runs `pbs/cron_forecast.sh` at quarter past every hour on Thursdays and Fridays:

```
15 * * * 4,5 /glade/work/cbecker/miles-credit-aiwq/climate/aiwq/pbs/cron_forecast.sh >> /glade/derecho/scratch/cbecker/aiwq_gen2/logs/cron.log 2>&1
```

Each call looks at the most recent Thursday init. Once all of its GEFS files (31 members x 13) are on NOAA's bucket,
it runs `run_forecast.sh`, which queues their download first, with `QUEUE=casper@casper-pbs`
(how the cron server reaches Casper's PBS) and `SUBMIT=1`, so the products are sent to AIWQ. It
records the outcome in
`$W/cron/{YYYYmmdd}_{model}.done` or `.failed`. `.done` means the jobs were queued; whether the upload worked is in the
`aiwq-submit` job log and the `SUBMITTED_*` file next to the products. Put `SUBMIT=0` in the line to only make the
products. An init is never submitted twice; delete its marker to retry it. Settings go at the front of the line,
for example `NOTIFY_EMAIL=you@ucar.edu MODEL=ep88 /glade/.../cron_forecast.sh` (`NOTIFY_EMAIL` makes PBS email when a
job aborts). The log file's directory must exist, because the shell opens it before the script runs.

Try it from a login node first; this goes through every check and prints the `qsub` commands without submitting:

```bash
DRY_RUN=1 climate/aiwq/pbs/cron_forecast.sh 2026-12-03
```

Each week uses about 5.3 V100 GPU-hours and adds about 122 GB of GEFS tiles and 72 GB of ensemble output to `$W`;
nothing is deleted automatically (the GEFS tiles can go once the ICs exist, since the bucket keeps them). Scoring is
not part of it.

### The conda env

Either activate the existing one (everyone can read it; you can't install into it):

```bash
module load conda && conda activate /glade/work/cbecker/conda-envs/credit-aiwq
```

The jobs always run the code of the checkout you start `run_forecast.sh` from, even in someone else's env.

Or build your own, from the root of your checkout (put the conda and pip caches on scratch if your work space is small):

```bash
module load conda && conda create -y -p <env-path> -c conda-forge python=3.12 esmpy xesmf && conda activate <env-path>
pip install "torch==2.11.*" --index-url https://download.pytorch.org/whl/cu126
pip install -e . && pip install --no-deps -e climate/camulator_gen2 -e climate/aiwq
pip install --no-deps --force-reinstall "torchvision==0.26.0+cu126" --index-url https://download.pytorch.org/whl/cu126
pip install pytest dask
```

The torchvision reinstall is needed because `pip install -e .` pulls the PyPI build, which fails at import with
`operator torchvision::nms does not exist`. Scoring against the AIWQ observations (`aiwq.score`) also needs
`pip install --no-deps ai_wq_package==3.29`. Sending to AIWQ runs in `SUBMIT_ENV` (see "Sending to AIWQ").

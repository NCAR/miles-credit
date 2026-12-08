# aiwq: AI Weather Quest pipeline for CAMulator (gen2)

Research port of the weekly AI Weather Quest (AIWQ) submission pipeline to CREDIT gen2 and the released
CAMulator (epoch 69). It lives on the unmerged `aiwq-gen2` branch and is not part of the `miles-credit` wheel.

```bash
pip install -e .                      # miles-credit (repository root)
pip install -e climate/camulator_gen2  # released-CAMulator custom objects
pip install -e climate/aiwq
```

Status, audit findings, decisions and data paths: [AIWQ_GEN2_STATUS.md](AIWQ_GEN2_STATUS.md).
This package has no submission code and holds no credentials.

## Running a forecast on Casper

From the root of your checkout, on a Casper login node, with a suitable conda env active (see below):

```bash
DRY_RUN=1 climate/aiwq/pbs/run_forecast.sh 2026-12-03   # checks only; prints the qsub commands
climate/aiwq/pbs/run_forecast.sh 2026-12-03             # released CAMulator (epoch 69)
climate/aiwq/pbs/run_forecast.sh 2026-12-03 ep88        # the live pipeline's checkpoint
```

The script checks every input first, then submits three PBS jobs, each starting only if the one before it succeeded:

| Job | Does | Time |
|---|---|---|
| `pbs/build_ics.pbs` | 31 GEFS initial conditions on the CAM grid, and the forcing | ~2 min, CPU |
| `pbs/ensemble.pbs` | 341 members x 32 days, a job array with one GPU per task | ~40 min on 8 V100s |
| `pbs/products.pbs` | weeks 3-4 quintile probabilities on the 1.5 degree grid | ~4 min, CPU |

Everything is written under `$W` (default `/glade/derecho/scratch/$USER/aiwq_gen2`): `ics/`, `forcing/`,
`ensembles/{YYYYmmdd}_00/{tag}/`, `products/{YYYYmmdd}/{tag}/` and `logs/`. `run_forecast.sh --help` lists the settings
(project `ACCOUNT`, `NTASK`, `GPU_TYPE`, `TF32`, `TAG`, `WEEKS`, ...); input paths are in `pbs/paths.sh`. Nothing is
sent to AIWQ.

Limits:
- It needs the raw GEFS tiles that the live AIWQ job downloads on each Thursday init, so it only runs for dates the
  live job has fetched (and that the scratch purge has not removed).
- The CESM quintile thresholds end on 2026-12-31. For later weeks the script stops and asks for `WEEKS=3` (or a newer
  thresholds file through `THRESHOLDS=...`).
- The model weights, Qtot clip ranges and thresholds are read from other users' directories (see `pbs/paths.sh` and
  `save_loc` in `configs/`). Some are on scratch and can be purged.

### Every week, by cron

Casper's login nodes don't allow `crontab`; NCAR runs cron jobs on `cron.hpc.ucar.edu` (`ssh` there, Duo, then
`crontab -e`). One line runs `pbs/cron_forecast.sh` at quarter past every hour on Thursdays and Fridays:

```
15 * * * 4,5 /glade/work/cbecker/miles-credit-aiwq/climate/aiwq/pbs/cron_forecast.sh >> /glade/derecho/scratch/cbecker/aiwq_gen2/logs/cron.log 2>&1
```

Each call looks at the most recent Thursday init. Once the live job's GEFS download for it is complete (all 31 members
with their 13 files, and nothing written for 30 minutes), it runs `run_forecast.sh` with `QUEUE=casper@casper-pbs`
(how the cron server reaches Casper's PBS) and `WEEKS=auto`, and records the outcome in `$W/cron/{YYYYmmdd}_{model}.done`
or `.failed`. An init is never submitted twice; delete its marker to retry it. Settings go at the front of the line,
for example `NOTIFY_EMAIL=you@ucar.edu MODEL=ep88 /glade/.../cron_forecast.sh` (`NOTIFY_EMAIL` makes PBS email when a
job aborts). The log file's directory must exist, because the shell opens it before the script runs.

Try it from a login node first; this goes through every check and prints the `qsub` commands without submitting:

```bash
DRY_RUN=1 climate/aiwq/pbs/cron_forecast.sh 2026-12-03
```

Each week uses about 5.3 V100 GPU-hours and adds about 72 GB of ensemble output to `$W`. Submitting to AIWQ and
scoring are not part of it: submission is the live job's, and scoring needs the observations, which need the team
token typed in by hand.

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
`pip install --no-deps ai_wq_package==3.29`.

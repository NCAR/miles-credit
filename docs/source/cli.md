# The CREDIT Command-Line Interface

The `credit` command is the single entry point for everything CREDIT does:
creating a config, validating it, fitting preprocessing scalers, training a
model, generating forecasts, evaluating them, and submitting jobs to an HPC
scheduler.  This page gives a high-level tour of each subcommand and when you
would reach for it in a typical forecasting workflow.

If you are new to CREDIT, the [Quickstart](quickstart.md) walks through the
most common path in order; this page is a reference for the full set of
commands.

---

## The typical workflow at a glance

```text
credit begin        →  credit check  →  credit preprocess  →  credit train  →  credit rollout
```

1. **`credit begin`** — interactively create a starter config.
2. **`credit check`** — validate the config without running anything.
3. **`credit preprocess`** — fit the normalization scalers from your training data.
4. **`credit train`** — train the model.
5. **`credit rollout`** — generate forecasts from a trained checkpoint.

On an HPC cluster you replace steps 3–5 with `credit submit`, which writes and
queues a batch script for you.

---

## `credit begin` — create a starter config

```bash
credit begin
credit begin -c my_run.yml
```

An interactive wizard that asks a series of plain-language questions — which
dataset, which variables, what date range, how many GPUs — and writes a
complete, valid CREDIT config file.  It detects whether you are on an NCAR
system (Derecho/Casper), NERSC Perlmutter, or a laptop, and tailors the
defaults accordingly (scratch paths, PBS/SLURM blocks, parallelism mode).

On an HPC system it asks for the project code to charge.  Press Enter to skip
it: the config then has no `pbs.project`, and `credit submit` uses
`$PBS_ACCOUNT` (or `$SLURM_ACCOUNT` on Perlmutter) at submit time.  Skipping is
the portable choice when you share configs or `$PBS_ACCOUNT` is already set in
your shell profile.

**When to use it:** the first time you set up an experiment, or when you want a
known-good starting point that you can then hand-edit for advanced options.

For ARCO-ERA5, the wizard asks which of the 137 model levels to use: `all`
(the default, which needs a lot of memory at 0.25°), `wxformer` (the 16 WXFormer v1
levels), or a comma-separated list of level numbers (1 = top, 137 = lowest). On
NCAR systems it writes `mem: 'auto'` in the `pbs:` block, so `credit submit` sizes the
memory request from the config (see `credit submit` below).

> The wizard runs `credit check` on the generated file automatically, so you
> know the config is valid before you leave the wizard.

---

## `credit init` — copy a built-in template

```bash
credit init --grid 0.25deg -o my_config.yml
credit init --grid 1deg --model wxformer -o my_config.yml
```

Copies one of the pre-shipped example configs into your working directory.
Unlike `credit begin`, it does not ask any questions — you get the template
as-is and edit it yourself.

**When to use it:** when you already know which template you want and prefer to
edit a file directly rather than answer prompts.

---

## `credit check` — validate a config

```bash
credit check -c my_run.yml
credit check -c my_run.yml --deep     # also try constructing the model
credit check -c my_run.yml --strict   # fail on warnings, not just errors
credit check -c my_run.yml --json     # machine-readable output
```

Resolves every registry key the config names (model type, trainer type, loss
type, dataset type, each pre/postblock), checks each block's arguments against
the real constructor signatures, cross-checks the channel layout against the
model geometry, verifies the loss postblock chain, and checks that every file
the config points at exists.  Each finding comes with a suggested fix.
For a `pbs:` block it also estimates the host memory the job needs: it reports what
`mem: auto` will request, and warns when a numeric or unset `mem` is below the estimate
or the estimate exceeds one node.

A missing scaler file is reported as INFO, not as a warning or error, because a
config fresh from `credit begin` has no scaler until you run `credit preprocess`.
INFO findings don't fail `--strict`.  In `--json` output they appear in
`findings` with `"severity": "info"` but aren't counted in `warnings`.  If you've already run `credit preprocess` and still see this
message, check `scaler_path` and `save_loc`: training will fail when it tries to
load the scaler.

**When to use it:** before submitting a job, after editing a config, or in a
CI pipeline.  A clean `credit check` means the config will at least start
without import or shape errors.

---

## `credit preprocess` — fit normalization scalers

```bash
credit preprocess -c my_run.yml
```

Reads your training data and fits a BridgeScaler (a standard scaler by default)
JSON file that the preblocks, loss, and metrics all reference.  This must run
once before training; the scaler file is written to the `scaler_path` of each
`bridgescaler_transform` preblock (`credit begin` sets it to
`{save_loc}/standard_scaler.json`).

Your config is also saved as `{save_loc}/model.yml` (with its change history tracked by git; see
[Config history in `save_loc`](Training.md)). Git must be installed.

**When to use it:** once, after `credit begin` and before `credit train`.  Re-run
it if you change the variables, levels, training date range, or any preblock
that runs before the scaler.

### Reusing existing mean/std files (`--from-stats`)

```bash
credit preprocess -c my_run.yml --from-stats mean.nc std.nc
```

Builds each `bridgescaler_transform` preblock's scaler JSON from mean/std NetCDF
files instead of fitting it on your data, for example the gen1-style statistics a
released model was trained with.  No data is read, so it runs in seconds on one
process, and the result transforms exactly like `(x - mean) / std`.  Each block's
`variables`, `data_types` and `spatial_variables` pick what goes in its file, as
they would for a fit.  Variables are matched by short name (`T` for
`CESM/prognostic/3d/T`), and the files must hold:

- **3-D variables:** one value per level.  If the files have more levels than
  the config, the source's `levels` are selected from the files' `level_coord`.
- **2-D variables:** a single value.
- **Variables in `spatial_variables`:** one value per gridpoint (per-gridpoint
  scaling, as CAMulator uses for `PS`).

Every selected variable must be in both files; narrow a block's `variables` to
leave the others out.  Only `scaler_type: standard` blocks are supported, and a
block may not follow a `log_transform` / `sqrt_transform`, since the files
describe the untransformed values.

---

## `credit train` — train a model

```bash
credit train -c my_run.yml
credit train -c my_run.yml --backend gloo
```

Launches distributed training using the settings in your config (batch size,
learning rate, epochs, scheduler, EMA, etc.).  Checkpoints are written to
`{save_loc}/checkpoint.pt` after each epoch.

**When to use it:** on a workstation or after a batch job has started.  On HPC,
use `credit submit --mode train` instead so the job goes through the scheduler.

---

## `credit rollout` — generate forecasts

```bash
credit rollout -c my_run.yml
credit rollout -c my_run.yml --init-time 2020-06-01T00 --save-dir /scratch/$USER/fcst
```

Runs autoregressive forecasts from a trained checkpoint and saves the output
to NetCDF or Zarr.  The `inference:` section of your config controls the
forecast length, init times, output format, and variable selection.

These flags override the config for a single run:

| Flag | Overrides | Notes |
|---|---|---|
| `--run-mode {batch,single}` | `inference.run_mode` | |
| `--init-time ISO8601` | `inference.single_forecast.start_datetime` | Implies `--run-mode single`; an error with `--run-mode batch` |
| `--save-dir DIR` | `inference.save_forecast` | |
| `-m, --mode {none,ddp,fsdp}` | `inference.mode` | Distributed backend; use `none` to run without `torchrun` |

`--init-time` takes a naive UTC time in ISO 8601 (`2020-06-01T00`, `2020-06-01 06:00`). A `Z` or
`+00:00` suffix is accepted; other offsets are rejected. Invalid times fail before any model loads.
`-m/--mode` (distributed backend), `--run-mode` (batch vs single forecasts) and
`credit submit --mode` (job type) are unrelated settings. Ensemble rollout (`--ensemble-size`)
is not yet supported for gen2.

**When to use it:** after training is complete and you want forecast fields for
evaluation or downstream analysis.

---

## `credit realtime` — operational-style single forecast

```bash
credit realtime -c my_run.yml --init-time 2024-01-15T00 --steps 40
```

Runs a single forecast from a specified initial time — useful for real-time or
near-real-time forecasting when you have a fresh analysis to initialize from.

**When to use it:** when you want one forecast from a specific time rather than
a batch of historical init times.

---

## `credit submit` — submit a job to the scheduler

```bash
# Preprocess + train on Casper
credit submit --cluster casper  --mode preprocess -c my_run.yml
credit submit --cluster casper  --mode train      -c my_run.yml --gpus 4

# Multi-node training on Derecho
credit submit --cluster derecho --mode train      -c my_run.yml --gpus 4 --nodes 2

# Rollout jobs
credit submit --cluster casper  --mode rollout    -c my_run.yml --jobs 1

# Realtime forecast job
credit submit --cluster casper  --mode realtime   -c my_run.yml --init-time 2024-01-15T00 --steps 40

# Preview the script without submitting
credit submit --cluster derecho -c my_run.yml --dry-run
```

Generates a PBS (Casper/Derecho) or SLURM (Perlmutter and other sites) batch
script and submits it.  For training, `--chain N` submits N back-to-back jobs
with `afterok` dependencies so each job resumes from the previous checkpoint
automatically.  `--reload` patches the config to resume from the last
checkpoint after a failure.  `--torchrun-args=<flags>` (or `torchrun_args:` in the
`pbs:`/`slurm:` block) adds extra flags such as `--numa-binding=node` to the
generated `torchrun` line; `credit rollout-ensemble` accepts the same flag.
`mem: auto` in the `pbs:` block (or `--mem auto`) sizes the memory request of train and
preprocess jobs from the config, never below the site default and capped at one node.
See [Memory requests](Training.md#memory-requests-mem-auto).

**Relative paths** in `save_loc`, `scaler_path`, and `inference.save_forecast` /
`predict.save_forecast` resolve against the directory containing the config file, not
the current directory.  This applies to `credit submit` and to `credit train` /
`preprocess` / `rollout` / `realtime`; `credit check` warns about each one.  The job
runs from a copy of the config with these paths made absolute, written to
`<save_loc>/job_configs/` when you submit, so later edits to your config do not affect
queued jobs.

`credit submit` charges the first account it finds, in this order:

1. `--account <PROJECT>` on the command line
2. `pbs.project` (or its alias `pbs.account`) in the config
3. the `$PBS_ACCOUNT` environment variable (`$SLURM_ACCOUNT` for SLURM sites)

Blank values (`--account ""`, `project: ""`, an empty variable) count as unset,
so they fall through to the next source.  There is no built-in default.  If none
of these is set, a PBS submit stops with an error that lists all three options;
`--dry-run` instead shows `#PBS -A <UNSET>` in the preview and prints a warning.
`credit check` reports which account will be charged, notes when `pbs.project`
overrides a different `$PBS_ACCOUNT`, and notes when a config has no `pbs:` block
and `$PBS_ACCOUNT` is unset.

Every submission is recorded as a *run*: `credit submit` prints its run id,
creates a run directory at `<save_loc>/.credit/runs/<run_id>/` (with a snapshot
of the config, the exact scripts submitted, and `run.json`), and appends it to
the run ledger at `~/.credit/runs/index.jsonl` (set `CREDIT_HOME` to move it).
The jobs run the config snapshot, and chained jobs run `config_reload.yml` from
the same directory, so editing your config after submitting cannot change a
queued job.  The batch script also records when each job starts and exits (and
if it was killed by walltime or `qdel`), and the trainer writes progress
events there; `credit status` reads them.

**When to use it:** on any HPC system where jobs must go through a scheduler.
On a laptop or interactive node, use `credit preprocess` / `credit train` /
`credit rollout` directly.

---

## `credit status` — list submitted runs

```bash
credit status                                  # every run in the ledger
credit status train-20261030T153207-a1b2       # one run in detail
credit status --json                           # machine-readable
```

Lists the runs recorded by `credit submit` with each run's state (`queued`,
`running`, `completed`, `stopped`, `failed`, `cancelled`) and the live
scheduler state of its jobs (one `qstat` per PBS server, or `sacct` on SLURM).
The detail view adds the job ids, exec host, walltime used, PBS's estimated
start time for queued jobs, exit codes, and the latest training progress.

---

## `credit remote-setup` — choose what credit-mcp may access

```bash
credit remote-setup                                            # interactive; suggests folders from your runs
credit remote-setup --root /glade/work/$USER/CREDIT_runs --yes # non-interactive
credit remote-setup --show                                     # print the current policy
```

Run this once in a shell on the HPC system before using credit-mcp. It writes
`~/.credit/remote.yaml`, the policy that limits what `credit.remote` can read,
list and write. Until that file exists, only runs already in the ledger are
visible, never your whole home, work or scratch area. Your home directory
itself, folders above it, and hidden folders can't be chosen.

The policy also turns on two features, unless you pass `--no-redact` or
`--no-audit`:
- masking of secrets (tokens, keys, passwords) in any text sent back
- an audit log at `~/.credit/audit.jsonl`, with one line per call

GPU-hour budgets are optional and limit what credit-mcp may submit to PBS or
SLURM (runs on the `local` scheduler are not counted):

```bash
credit remote-setup --root /glade/work/$USER/CREDIT_runs --yes \
    --max-gpu-hours-per-plan 200 --max-gpu-hours-per-day 1000
```

- `--max-gpu-hours-per-plan H`: a plan estimated above `H` GPU-hours is refused
  unless a person types its GPU-hours to confirm it.
- `--max-gpu-hours-per-day H`: the GPU-hours submitted in any rolling 24 hours,
  plus those a new submit would add, may not exceed `H`. This limit has no
  override. Resubmitting a run that is already fully queued adds nothing.

They are written as a `budgets:` block in `remote.yaml`. A plan whose GPU-hours
can't be estimated (no walltime) is refused while any budget is set. When several
policy files set a budget, the smallest value applies. A budget that isn't a
positive number counts as 0, so nothing can be submitted until it is fixed.
Running `credit remote-setup` again without these flags keeps the existing
budgets. The GPU-hours actually submitted are recorded in `~/.credit/budget.jsonl`
in your real home directory.

Choosing folders is deliberately a command you run yourself. No MCP tool can
change it. See [remote.md](remote.md).

---

## `credit convert` — upgrade a v1 config to v2

```bash
credit convert -c old_v1_config.yml
credit convert -c old_v1_config.yml -o new_v2_config.yml
```

Interactively converts a legacy CREDIT v1 config to the gen2 nested data
schema, adding the new trainer features (EMA, TensorBoard, scheduler) and PBS
settings along the way.  As in `credit begin`, leave the PBS account blank to
charge `$PBS_ACCOUNT` at submit time instead of writing it into the config.

**When to use it:** when you have an older config from a previous CREDIT
version and want to bring it up to the current schema.

---

## `credit plot` — quick visualization of a prediction

```bash
credit plot -c my_run.yml --field VAR_2T --denorm
credit plot -c my_run.yml --field temperature --level 5 --denorm
```

Loads a checkpoint, runs one forward pass on a validation sample, and produces
a 3-panel global map (truth | prediction | difference).  Runs on CPU — no GPU
required.

`--denorm` converts to physical units by running the prediction-side blocks of
`postblocks.per_step` (`reconstruct`, the inverse `bridgescaler_transform`, and any
`exp_transform`/`square_transform`); physics fixers and diagnostics are skipped.  A config
that normalizes with the mean/std `era5_normalizer` preblock instead is inverted directly
from its `mean_path`/`std_path` files.  With neither, `credit plot --denorm` exits with the
fix and `credit check` reports it as INFO.  `postblocks.per_step` is also the training chain,
so adding an inverse scaler there changes what the loss scores (physical units with
`loss.type: base`); don't add one just to plot.  Without `--denorm` the plot shows normalised
values.  Each plot shows the first sample and its first output time step.  `--field` takes
the variable names from your `data.source` config, or a full key such as
`ERA5/prognostic/2d/VAR_2T`, for any data source and with or without `--denorm`.

**When to use it:** to eyeball whether the model is producing realistic
weather patterns after a few epochs of training.

---

## `credit metrics` — WeatherBench2-style evaluation

```bash
credit metrics --netcdf /path/to/forecasts --out scores.csv
credit metrics --csv /path/to/scores --plot figures/ --label WXFormer-v2
```

Computes RMSE, ACC, and scorecard plots from forecast output in the
WeatherBench2 style.

**When to use it:** after rollout, to quantify forecast skill against ERA5
truth and compare against baselines.

---

## `credit ask` — AI assistant

```bash
credit ask "why is my training loss stuck at 2.5?"
credit ask -c my_run.yml "why did my training run crash?"
```

An AI assistant that can answer questions about CREDIT, debug configs, and
(when an Anthropic key is set) read files and run commands in agent mode.
Free providers (Groq, Google) work for quick questions; Anthropic enables full
agent mode.

**When to use it:** when you are stuck and want a guided answer rather than
reading the docs end-to-end.

---

## Quick reference

| Command             | What it does                           | Needs a trained model? |
|---------------------|----------------------------------------|------------------------|
| `credit begin`      | Interactive config wizard              | No                     |
| `credit init`       | Copy a built-in template               | No                     |
| `credit check`      | Validate a config                      | No                     |
| `credit preprocess` | Fit normalization scalers              | No                     |
| `credit train`      | Train a model                          | No                     |
| `credit rollout`    | Generate forecasts                     | Yes                    |
| `credit realtime`   | Single forecast from a given init time | Yes                    |
| `credit submit`     | Submit any of the above to a scheduler | Depends on mode        |
| `credit status`     | List submitted runs and their state    | No                     |
| `credit convert`    | Upgrade a gen 1 config to gen 2        | No                     |
| `credit plot`       | Quick truth-vs-prediction map          | Yes                    |
| `credit metrics`    | WeatherBench2-style skill scores       | Yes                    |
| `credit ask`        | AI assistant                           | No                     |

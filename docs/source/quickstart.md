# Get Started

With these instructions, you can get from zero to running a training session in under 10 minutes.

This guide (and everything under *Generation 2 Components*) describes CREDIT
**Gen 2**, the current pipeline. If you have inherited an older config or are
unsure which generation you are looking at, see
[Gen 1 vs Gen 2](gen2_overview.md#gen-1-vs-gen-2-which-one-am-i-using).

---

## 1. Install CREDIT 

::::{tab-set}


:::{tab-item} Casper
### NCAR Casper
The [NCAR Casper](https://ncar-hpc-docs.readthedocs.io/en/latest/compute-systems/casper/) is a heterogeneous cluster
for data analysis, visualization, and AI/ML. For ML activities, it contains nodes with multiple generations of GPUs
ranging from NVIDIA V100s, A100s, and H100s as well as AMD MI300As. All NVIDIA GPUs on Casper work with CUDA 12.6. 
Only A100s and H100s work with newer versions of CUDA. CUDA 13 (the default CUDA for PyTorch) does not work on Casper.

If you want to use the AMD GPUs, you will need to build a separate environment with a PyTorch built on ROCm 6.4.

Casper is well-suited for single node CREDIT training and inference and can support CREDIT training for 1 degree
global models and short experimental runs or interactive applications. 

To install CREDIT on Casper:
```bash
module load conda
conda create -n credit-casper -y python=3.13 uv 
conda activate credit-casper
# NVIDIA GPUs 
uv pip install miles-credit --extra-index-url https://download.pytorch.org/whl/cu126
# AMD GPUs
uv pip install miles-credit --extra-index-url https://download.pytorch.org/whl/rocm6.4
```
:::

:::{tab-item} Derecho
### NCAR Derecho
The NCAR Derecho system contains GPU nodes with 40 GB NVIDIA A100s linked with Cray Slingshot interconnect. If 
you plan to conduct multi-node training or inference, you will need to use our special install script
for Derecho to ensure that PyTorch is configured to route distributed operations over the fastest network.

To install CREDIT on Derecho:
```bash
module load conda
git clone https://github.com/NCAR/miles-credit.git
cd miles-credit
./create_derecho_env.sh # Will install in the credit-derecho conda environment
```
:::

:::{tab-item} Linux/Mac
### Linux/Mac Systems
If you are running CREDIT on a Mac or a system with up-to-date GPU libraries
and no other weirdness, you can follow the following path to installing CREDIT.
```bash
conda create -n credit -y python=3.13 uv
conda activate credit
uv pip install miles-credit
```

Or install the main development branch:

```bash
conda create -n credit -y python=3.13 uv
conda activate credit
git clone https://github.com/NCAR/miles-credit.git
cd miles-credit
uv pip install -e ".[develop]"
```

```{note}
Spherical-harmonic features (the gen1 SKEBS postblock, `spherical` ensemble noise, the pole/diffusion
filter, and spectral verification) need the optional `spectral` extra, which installs `torch-harmonics`
and `segmentation-models-pytorch`: `uv pip install "miles-credit[spectral]"`. The `develop` extra
already includes it.

torch-harmonics 0.9.x wheels each support exactly one torch minor version (0.9.4 needs torch 2.14), and
0.8.0 is built from source against whatever torch you have. Without a torch pin, pip or uv may
**replace your installed torch** to fit the newest wheel. To keep your torch, pin it in the same command,
e.g. `uv pip install "miles-credit[spectral]" "torch==$(python -c 'import torch; print(torch.__version__)')"`.
Check the result with `python -c "import torch_harmonics"`. The `unet` and `unet_downscaling` models moved to
[credit-zoo](https://github.com/NCAR/credit-zoo).
```

:::

::::

Verify the install worked:

```bash
credit --help
```

## 2. Generate a config

After installing CREDIT, use `credit begin` to create a config file and
an experiment directory. The wizard will ask you questions about datasets 
and some model settings. Modify the config file later with more advanced options.

For a laptop-runnable starting point, see
`config/gen_2/examples/weatherbench2_era5_wxformer_tiny.yml`, which streams a
small WeatherBench2 ERA5 subset from the cloud — no local data required. Its
`save_loc` and `scaler_path` point to NCAR's `scratch` directory, so change
both to local paths first.

### What the config contains

The config is one YAML file that describes the whole experiment. Its top-level
sections are:

- `data:` and `validation_data:`: the [data sources and variables](Datasets.md),
  and the date ranges used for training and validation
- `preblocks:`: [steps that prepare data for the model](Preblocks.md), such as
  normalization
- `model:`: the [model architecture](Models_gen2.md)
- `postblocks:`: [steps that process the model output](postblocks_gen2.md), such
  as converting back to physical units
- `loss:`: the [loss function](Losses.md) that training minimizes
- `trainer:`: [training settings](Training.md#trainer-configuration) such as
  batch size, number of epochs, and parallelism
- `inference:`: [forecast settings](Inference.md#gen2-current-inference): which
  start times to run, how long each forecast is, and where output goes
- `pbs:` (HPC systems only): job settings used by `credit submit`

Many [`credit` commands](cli.md) read it directly. The *Config Settings* page in
the sidebar describes the Gen 1 format; for Gen 2, use the annotated reference
config linked at the end of this step.

### Validating a config with `credit check`

`credit check` resolves everything a config names without running anything: every
registry key (`model.type`, `trainer.type`, `loss.type`, `dataset_type`, each
pre/postblock `type`), every block's `args` against the real constructor
signature, the channel layout against the model geometry, the BaseLoss
target-twin postblock chain, and the existence of every file the config points
at. Each finding comes with the fix where the fix is unambiguous.

```bash
credit check -c my_experiment.yml            # static checks, no data touched
credit check -c my_experiment.yml --deep     # also construct model/blocks/loss
credit check -c my_experiment.yml --strict   # exit non-zero on warnings too
credit check -c my_experiment.yml --json     # machine-readable output
```

Note that gen2 `forecast_len` is 1-indexed and counts sequential rollout steps
per training sample (each prediction/target is always a single step):
`forecast_len: 1` means a single-step prediction, unlike gen1's 0-indexed
convention where `0` meant a single step.

> **More detail**: for a complete runnable example, see
> [`config/gen_2/examples/example-end-to-end.yml`](https://github.com/NCAR/miles-credit/blob/main/config/gen_2/examples/example-end-to-end.yml),
> which exercises the full `credit preprocess` → `credit train` →
> `credit rollout` sequence out of the box. The fully annotated gen2 reference config is
> [`config/gen_2/examples/example-v2026.2.yml`](https://github.com/NCAR/miles-credit/blob/main/config/gen_2/examples/example-v2026.2.yml).
> | [Datasets guide](Datasets.md) | [Models](Models_gen2.md) | [Training guide](Training.md)

## 3. Fit the scalers with `credit preprocess`

`credit preprocess` streams through the training data and fits the
[bridgescaler](https://github.com/NCAR/bridgescaler) normalization scalers used
by the `bridgescaler_transform` preblock, saving the fitted scaler as JSON at the `scaler_path` given in your
config. Training will fail without this file, so run it once before your first
training job (and re-run it if you change the variables, levels, training date
range, or any preblock that runs before the scaler).

### Run locally

```bash
credit preprocess -c my_experiment.yml
```

### Submit on NCAR HPC

```bash
credit submit --cluster casper -c my_experiment.yml --account <ACCOUNT_KEY> --mode preprocess
```

`credit begin` suggests `credit submit --mode preprocess` as the next step on
HPC systems.

### Why the data is scaled

Weather variables differ by orders of magnitude: surface pressure is around
100,000 Pa, while specific humidity stays below about 0.03 kg/kg. The
`bridgescaler_transform` preblock rescales each variable with statistics fitted
on your training data before the model sees it (by default a standard scaler:
subtract the mean, divide by the standard deviation), and a
`bridgescaler_transform` postblock converts the predictions back to physical
units.

## 4. Start a training job

### Train locally (laptop / workstation / single GPU)

If you are not on an HPC cluster, run training directly:

```bash
credit train -c my_experiment.yml
```

This works on a Mac, a CPU-only machine, or a single-GPU workstation. The rest
of this step covers batch submission on NCAR HPC (Casper/Derecho) with
`credit submit`.

### Submit

`credit submit` automatically figures out how many jobs to chain from
`trainer.epochs / trainer.num_epoch` in your config — you don't need to
calculate it yourself.

```bash
# Casper — chain computed automatically from config.  Override gpu count to 4.  Be sure to use your authorized account key.
credit submit --cluster casper -c my_experiment.yml --account <ACCOUNT_KEY> --gpus 4

# Derecho — 1 node × 4 GPUs
credit submit --cluster derecho -c my_experiment.yml --account <ACCOUNT_KEY> --gpus 4 --nodes 1

# Derecho — multi-node (e.g. 4 nodes × 4 GPUs = 16 GPUs total)
credit submit --cluster derecho -c my_experiment.yml --account <ACCOUNT_KEY> --gpus 4 --nodes 4
```

Before submitting, `credit submit` always prints a job plan:

```
====================================================
  Job plan
====================================================
  Cluster  : casper
  Config   : my_experiment.yml
  GPUs     : 4 GPU(s)
  Walltime : 12:00:00 per job
  Chain    : 14 jobs  (70 epochs ÷ 5 per job)
  DataLoader memory est. : ~8 GB
====================================================
```

If the memory estimate is high (> 24 GB) it will warn you to reduce
`thread_workers` or `prefetch_factor` before the job hangs silently.

Override the chain length manually if needed:

```bash
credit submit --cluster casper -c my_experiment.yml --gpus 4 --chain 5
```

Preview the full PBS script without submitting:

```bash
credit submit --cluster casper -c my_experiment.yml --gpus 4 --dry-run
```

Job 1 starts immediately; jobs 2–N are queued with PBS `afterok` and start
automatically when the previous job succeeds.

### Resuming a failed chain

If a job fails mid-run (preemption, node fault), the remaining `afterok` jobs
are cancelled by PBS. Restart from the last good checkpoint:

```bash
credit submit --cluster derecho -c my_experiment.yml --gpus 4 --nodes 1 --reload --chain 5
```

`--reload` patches the config to set `load_weights: True` and all related
reload flags automatically — no manual YAML editing required.

> **More detail**: [Training guide](Training.md) | `credit submit --help`

## 5. Monitor progress

### Training log

The trainer writes a CSV after every epoch to your config's `save_loc`
directory (e.g. `/glade/derecho/scratch/$USER/CREDIT_runs/my_experiment` on NCAR HPC):

```bash
# Quick check: last 5 epochs
tail -5 <save_loc>/training_log.csv
```

Columns include `epoch`, `train_loss`, `valid_loss`, the combined verification
metrics, and `lr`. By default (`trainer.save_metric_vars: True`) per-variable
columns (`train_loss_var/<var>`, `valid_loss_var/<var>`, per-variable metrics)
are also written, which makes it easy to see which variable is driving the
loss; set `save_metric_vars: False` or a list of variable names to trim the
CSV.

**What healthy training looks like:**
- Loss should decrease steadily each epoch
- `valid_loss` should track `train_loss` (not diverge)

The absolute loss magnitude depends on your loss configuration: gen2 losses
operate in physical units, so the value scales with the variables' units and
the `var_weighting` choice (e.g. `inverse_variance` weighting brings the
initial loss to order 1). Trends and train/validation agreement matter more
than the absolute number.

### TensorBoard

```bash
tensorboard --logdir <save_loc>/tensorboard
```

Then open `http://localhost:6006` in your browser.
On HPC you will need SSH port-forwarding — see [Monitoring with TensorBoard](tensorboard.md).

## 6. Run a rollout

Once training has produced a checkpoint, `credit rollout` steps the model forward
autoregressively from a schedule of initial conditions and writes the forecasts
to disk. The same config used for training drives inference. The `inference:`
block controls which init times are run, how long each forecast is, and where
output goes:

```yaml
inference:
  run_mode: batch                   # batch (many init times) | single (one init time)
  mode: none                        # none | ddp | fsdp
  save_forecast: '/glade/derecho/scratch/$USER/CREDIT_runs/my_experiment/rollout'

  batch_forecast:                   # used when run_mode: batch
    forecast_length: "10d"          # total forecast duration per init time
    first_init_date: "2020-01-01"   # must be within the data date range
    last_init_date: "2020-01-10"
    init_interval: "12h"

  single_forecast:                  # used when run_mode: single
    forecast_length: "10d"
    start_datetime: "2020-06-01T00:00Z"
```

Rollout has no truth data, so if your training `postblocks:` include the
`y_target_processed` target twin used by the `base` loss, give inference its own
`inference.postblocks` chain without it (see
[`example-end-to-end.yml`](https://github.com/NCAR/miles-credit/blob/main/config/gen_2/examples/example-end-to-end.yml)
for a complete example).

### Run locally

```bash
credit rollout -c my_experiment.yml
```

Set `run_mode: single` to run just the one forecast in `single_forecast`, which
is a fast way to confirm the rollout works before launching a full batch.

### Submit on NCAR HPC

```bash
# Preview the PBS script first
credit submit --cluster casper -c my_experiment.yml --account <ACCOUNT_KEY> --mode rollout --gpus 1 --dry-run

# Then submit
credit submit --cluster casper -c my_experiment.yml --account <ACCOUNT_KEY> --mode rollout --gpus 1
```

Rollout jobs are independent, so there is no `afterok` chain like training.

Output lands in `save_forecast/<YYYYMMDD_HHMMZ>/`, one subdirectory per init time,
as NetCDF (or Zarr) files in physical units. `inference.output.group_by` sets the file
granularity (one file per step, day, month, or whole run). These forecasts are the
input for evaluation with
[`credit metrics`](cli.md#credit-metrics--weatherbench2-style-evaluation) and
for any downstream analysis.

> **More detail**: [Inference guide](Inference.md) | `credit rollout --help`

## 7. Reviewing the Output

Training and rollout write their files to the paths set in the config. The
comment on each line names the command that writes it.

```text
<scaler_path>              # credit preprocess: fitted scaler JSON, one per scaler preblock
                           # (credit begin sets it to <save_loc>/standard_scaler.json)
<save_loc>/                # credit train
├── checkpoint.pt          # FSDP runs keep the weights in model_checkpoint.pt and optimizer_checkpoint.pt
├── checkpoint_ema.pt      # only if trainer.use_ema is on
├── training_log.csv
├── tensorboard/           # only if trainer.use_tensorboard is on
└── logs/                  # PBS job logs, only for jobs sent with credit submit
<save_forecast>/           # credit rollout
└── <YYYYMMDD_HHMMZ>/      # one subdirectory per init time
    └── *.nc or *.zarr     # physical units; inference.output.group_by sets how many files
```

Rollout uses the same scaler file to normalize its inputs and convert
predictions back to physical units.

## 8. Visualize a prediction

For a quick look at what the model has learned, `credit plot` loads the latest
checkpoint, runs a single forward step on the first validation sample, and
draws a 3-panel global map (truth | prediction | difference) for any field.
It does not read rollout output, so you can use it during training as soon as
one checkpoint exists:

```bash
# Denormalised to physical units (K for temperature, Pa for pressure)
credit plot -c my_experiment.yml --field VAR_2T --denorm

# Multiple fields at once
credit plot -c my_experiment.yml --field VAR_2T SP VAR_10U --denorm

# Specific pressure level (index into your levels list)
credit plot -c my_experiment.yml --field temperature --level 5 --denorm
```

`--denorm` runs the inverse scaler from your `postblocks.per_step` (or inverts the
`era5_normalizer` preblock's mean/std files) to show physical units. `--field` takes the variable names from your `data.source` config (use the full key,
e.g. `ERA5/prognostic/2d/VAR_2T`, if a short name is ambiguous). Plots are saved to
`<save_loc>/plots/`. No GPU required — runs on CPU.

**What to look for:**

| What you see | Meaning |
|---|---|
| Recognisable weather patterns after ~10 epochs | Training is going well |
| Uniform grey prediction | Too few epochs, or LR/normalisation problem |
| Loss > 100 or growing | Check `scaler_path` in the `bridgescaler_transform` pre/postblocks (or `mean_path` / `std_path` if using the `era5_normalizer` preblock) |
| Small smooth difference map | Model is converging correctly |

> **More detail**: `credit plot --help`

## 9. Get help from the AI assistant

`credit ask` is a unified AI assistant — it automatically runs in agent mode (reads files,
runs commands, iterates) when Anthropic is available, or falls back to simple chat
(Groq, Gemini, OpenAI) otherwise.

```bash
pip install "miles-credit[ask]"

# Set whichever key you have — free options work well for quick questions:
export GROQ_API_KEY=gsk_...           # https://console.groq.com       (free, no card needed)
export GOOGLE_API_KEY=AIza...         # https://aistudio.google.com    (free)
export OPENAI_API_KEY=sk-...          # https://platform.openai.com
export ANTHROPIC_API_KEY=sk-ant-...   # https://console.anthropic.com  (enables agent mode)

credit ask "how do I resume a failed Derecho job?"
credit ask -c my_experiment.yml "my loss stopped decreasing at epoch 12, what should I check?"
```

| Provider | Env var | Mode | Cost |
|----------|---------|------|------|
| **Anthropic** | `ANTHROPIC_API_KEY` | Agent (multi-turn, reads files) | ~$0.01–0.05/session |
| OpenAI | `OPENAI_API_KEY` | Simple chat | Pay-per-use |
| Google | `GOOGLE_API_KEY` | Simple chat | Free |
| Groq | `GROQ_API_KEY` | Simple chat | Free tier (no card needed) |

Priority when multiple keys are set: Anthropic agent → OpenAI → Google → Groq.

```bash
# Agent mode: reads your PBS log, config, and source to give a specific answer
credit ask -c my_experiment.yml "why did my training run crash?"
credit ask -c my_experiment.yml "review this config before I start a 200-epoch run on 8 H100s"
credit ask "what PBS jobs are running and how much walltime do they have left?"
```

See the full [AI Assistant documentation](agent.md) for all examples, options, and cost details.

## Common problems

| Symptom | Fix |
|---------|-----|
| Training hangs on startup, no error | DataLoader is using too much RAM. Set `thread_workers: 1` and `prefetch_factor: 1` in your config. |
| `RendezvousConnectionError` on Derecho | Use `--nodes 1` so the job gets `torchrun --standalone` instead of MPI rendezvous. |
| `ANTHROPIC_API_KEY is not set` | Run `export ANTHROPIC_API_KEY=sk-ant-...` or add it to `~/.bashrc`. |
| PBS chain cancelled after job failure | Expected — PBS `afterok` cancels remaining jobs. Use `--reload --chain N` to restart. |
| Checkpoint not found on first run | Normal — set `load_weights: False` in config (the default). |
| Out of GPU memory | Reduce `train_batch_size`. For 0.25° start with `train_batch_size: 1`. |

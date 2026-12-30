# AGENTS.md

This file provides guidance to Coding Agents (e.g. Anthropic Claude, OpenAI Codex, GitHub Copilot, Anysphere Cursor, etc.) when working with code in this repository.

## About

CREDIT (Community Research Earth Digital Intelligence Twin) is NSF NCAR's open-source platform for training
and deploying AI atmospheric prediction models (PyTorch). It targets both single-GPU laptops/workstations
and multi-node HPC (NCAR Casper/Derecho) via PBS.

## Commands

```bash
# Install (editable, no-deps into a pre-built shared conda env on Casper/Derecho)
pip install -e . --no-deps

# Install with dev extras (ruff, pytest, docs, jupyter) — general/non-NCAR envs
pip install -e ".[develop]"

# Lint & format (also runs via pre-commit)
ruff check --fix
ruff format

# Run the full test suite
pytest

# Run a single test file / test
pytest tests/test_models.py
pytest tests/test_models.py::test_crossformer_forward

# Coverage (matches CI)
pytest --cov=credit --cov-branch --cov-report=xml
```

Notes on testing:
- `tests/manual/` is excluded from collection (`norecursedirs` in `pyproject.toml`) — it holds
  multi-GPU/MPI/HPC tests that can't run on CI runners (see `tests/manual/gen2_parallelism/README.md`).
  Run these manually on Casper/Derecho via the `.pbs` scripts there.
- `tests/CI_CIRRUS/` is a separate self-hosted-runner GPU smoke test (real GFS init + rollout), not part
  of the standard `pytest` run.
- CI runs `pytest` on Python 3.11/3.12/3.13 with CPU-only torch (`ubuntu-latest`), so don't assume
  a GPU is present when writing tests.
- Several dataset tests stream real data from AWS/GCS (HRRR, WeatherBench2/ARCO ERA5, GOES, MRMS);
  on a slow or offline connection they run long or fail (e.g. 0-byte GRIB downloads). `SKIP_REMOTE=1`
  skips the HRRR remote tests (`tests/test_hrrr.py`, `tests/test_hrrr_download.py`). A full local run
  is ~8 min on a good connection.
- Small model configs used by the tests live under `config/`, not `tests/`: `tests/test_models.py` builds
  models from `config/gen_1/applications/other_models/*_test.yml` (e.g. `wxformer_1dg_test.yml`, a CPU-sized
  CrossFormer with spectral norm), and other tests read from `config/`.

## The `credit` CLI

Single entrypoint (`credit/cli/`, registered as `credit = credit.cli:main`): `init`, `begin`, `check`,
`preprocess`, `train`, `rollout`, `rollout-ensemble` (deprecated), `realtime`, `submit`, `plot`, `metrics`,
`convert`, `ask`.

`credit begin` (`credit/cli/_begin.py`) is the interactive config wizard: prompts for dataset/model/PBS
choices, emits a validated starter config, and self-checks it via `python -m credit.cli check`.

`credit check -c config.yml [--deep] [--strict] [--json]` (`credit/cli/_check.py`) statically validates a gen2
config: resolves every registry key, binds each block's `args` against its real constructor signature,
cross-checks the channel layout and model geometry, verifies the BaseLoss target-twin postblock chain, and
existence-checks every path. Exits 1 on errors. When adding a registry entry, config key, or structural
constraint, add the matching check there — it is the fastest way for users to find the mistake.

`credit submit --cluster {casper,derecho} -c config.yml --gpus N [--nodes N] [--dry-run]` generates and
optionally submits a PBS batch script (`credit/pbs.py`), auto-chains multiple jobs via `afterok` dependencies
based on `trainer.epochs / trainer.num_epoch`, and resolves the PBS account as
CLI flag → config `pbs.project` (alias `pbs.account`) → `$PBS_ACCOUNT` env var, with no built-in default: a real
submit exits if none is set, `--dry-run` renders `<UNSET>`. Always sanity-check with `--dry-run` first.

There are also legacy standalone entry points (`credit_train_gen1`, `credit_rollout_realtime`,
`credit_gfs_init`, etc., see `pyproject.toml` `[project.scripts]`) kept for backward compatibility —
prefer the unified `credit` CLI for new work.

## Architecture

### gen1 vs gen2 — the central fork in this codebase

CREDIT has two parallel generations of the data/training pipeline living side by side. Know which one
a file belongs to before editing it:

|              | gen1 (legacy)                          | gen2 (current)                                    |
|--------------|------------------------------------------|----------------------------------------------------|
| Trainer      | `credit/trainers/trainerERA5gen1.py` (`trainer.type: era5-gen1`/`era5`) | `credit/trainers/trainer_gen2.py` (`trainer.type: gen2`/`era5-gen2`) |
| Dataset      | `credit/datasets/gen_1/` — flat schema  | `credit/datasets/gen_2/` — nested `data.source.<name>` schema, typed channels (`prognostic`/`dynamic_forcing`/`static`/`diagnostic`) via `gen_2/schema.py` |
| `forecast_len` semantics | `0` = single step | `1` = single step (gen2 is 1-indexed) |
| Pre/post-processing | conservation fixers called directly (`credit/postblock/gen1.py`) | explicit `build_preblocks`/`apply_preblocks` and `build_postblocks`/`apply_postblocks` pipeline stages |
| Config location | `config/gen_1/` | `config/gen_2/` |

Both trainers inherit `credit/trainers/base_trainer.py`. `credit convert` migrates a v1/gen1 config to gen2
(bumps `forecast_len`/`valid_forecast_len` by 1, retargets `trainer.type`, prompts for EMA/TensorBoard/PBS
settings). Prefer gen2 for new work; gen1 is kept for reference/reproducibility (see `config/gen_1/arXiv_2024/`).

### Registry pattern (extensibility)

Seven subsystems — models, trainers, datasets, preblocks, postblocks, losses, metrics — are selected purely
by a string key in the config (`model.type`, `trainer.type`, `data.source.<name>.dataset_type`, etc.),
resolved through per-package `_REGISTRY` dicts with lazy imports:
- `credit/models/__init__.py` → `load_model(conf)`, keys like `crossformer`, `wxformer`, `unet`, `fuxi`, `swin`, `graph`
- `credit/trainers/__init__.py` → `load_trainer(conf)`, keys like `era5-gen1`/`era5`, `gen2`/`era5-gen2`,
  `era5-diffusion`, `era5-ensemble`, `ic-opt`
- `credit/datasets/`, `credit/preblock/`, `credit/postblock/`, `credit/losses/`, `credit/metrics/`, `credit/trainers/`
  all follow the same `register_*` decorator pattern (`register_trainer` mirrors `register_model`, requiring the
  class subclass `credit.trainers.base_trainer.BaseTrainer`). Prefer a dataset/preblock/model/postblock/loss
  over a custom trainer: `rollout_gen2.py` duplicates the trainer's inner loop rather than calling it, so a
  changed training loop isn't reflected at inference (see "Before you write a custom trainer" in `docs/source/Custom.md`)

`credit/registry.py` (`load_custom_objects`) is the meta-layer: a config's `custom_objects:` block lets users
plug in their *own* classes (must subclass the relevant `Base*` class) by dotted import path, without
touching CREDIT source — see the docstring in that file for the full YAML shape. When adding a new built-in
model/trainer/dataset/pre/postblock/loss/metric, register it the same way rather than special-casing it
elsewhere.

### Gen 2 loss & metrics frameworks

- `credit/losses/base.py` (`loss: {type: base, args: {...}}`) — `BaseLoss` scores per-variable in
  **physical units** on the postblock output: `y_processed` vs the target twin `y_target_processed`
  (same postblock chain applied to `y`; the prediction `reconstruct` needs `detach: false`).
  Per-variable weighting via `var_weighting` (`inverse_variance` default, from the fitted bridgescaler).
  Univariate losses must be elementwise; ensemble CRPS losses are rejected **except `ring-crps`**, whose
  ensemble lives across data-parallel ranks (see `credit/losses/crps.py`).
- `credit.losses.effective_loss_name(loss_conf)` resolves the univariate `training_loss` inside a BaseLoss
  section — the trainer/app use it to key ensemble setup (e.g. ring-crps shared batches), so use it rather
  than reading `loss.type` directly when detecting the loss family.
- `credit/metrics/` — gen2 metrics (`BaseVariableMetric`/`BaseCombinedMetric` in `base.py`, ACC/anomaly in
  `anomaly.py`) are called as `metric(full_data_dict)`; gen1 metrics live in `credit/metrics/gen_1/`.
  Per-variable metric/loss columns in `training_log.csv` are governed by `trainer.save_metric_vars`
  (default `True`).

### Pipeline stages around the model forward pass

`credit/preblock/` and `credit/postblock/` are composable `nn.Module` stages (`base.py` in each dir) with
`forward(batch: dict) -> dict` and a `from_config` classmethod, configured under `preblocks.ic_only` /
`preblocks.per_step` and `postblocks.per_step` / `postblocks.post_rollout` in the YAML. Preblocks assemble
and normalize model inputs (`norm.py`, `scaler.py`, `log.py`, `regrid.py`, `concat.py`); postblocks
denormalize and enforce physical constraints (`conservation.py`, `mslp.py`, `pressure_interp.py`,
`wind_filter.py`). Every gen2 preblock chain must end with `concat`; every gen2 postblock chain starts
with `reconstruct` (its inverse).

Gotcha when writing configs: bridgescaler defaults to `channels_last=True`, but CREDIT tensors are
channels-first, so `BridgeScalerTransform` defaults `scaler_params.channels_last` to `False` when it
**fits a new scaler** (via `credit preprocess`) — override it explicitly only if you have a reason to.
Transform-only use of an already-fitted scaler is unaffected. Separately, a scaler's `spatial_variables`
(grid-wise scaling) must match between the preblock that fits it and the postblock that applies it, or
the postblock's column-count check fails on the first training batch — `credit check` validates this.

### Training state, resume and parallelism

Both trainers share the epoch loop in `credit/trainers/base_trainer.py` (`fit`), so changes there affect
gen1 and gen2.

- **Building and resuming state**: `load_model_states_and_optimizer` (`credit/trainers/utils.py`) creates the
  AdamW optimizer, scheduler and AMP scaler and, on resume, restores them from `save_loc/checkpoint.pt`
  (keys `epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `scaler_state_dict`).
  Resume is driven by `trainer.load_weights`, `load_optimizer`, `load_scheduler`, `load_scaler`,
  `reload_epoch` and `start_epoch`; `update_learning_rate` overrides the restored LR. The three `load_*`
  flags are not independent: if all are false, only the model weights load (fresh optimizer, scheduler
  and scaler); if any is true, the full-restore path runs, where the optimizer state loads only with
  `load_optimizer`, but scheduler and scaler state load whenever `start_epoch > 0`, whatever
  `load_scheduler`/`load_scaler` say. Gen1 `trainer.mode: fsdp` reads the model and optimizer from
  `model_checkpoint.pt` and `optimizer_checkpoint.pt` instead. Users resume long runs
  across CREDIT versions, so checkpoints written by older versions must keep loading —
  `_migrate_legacy_checkpoint` exists for this. A change to anything saved in the checkpoint needs a
  save → resume test against an uninterrupted run.
- **Schedulers** (`credit/scheduler.py`, `load_scheduler`, `trainer.scheduler.scheduler_type`): `lambda`,
  `plateau`, `cosine-annealing`, `cosine-annealing-restarts`, `linear-warmup-cosine`. The last two step
  every batch (`update_on_batch`); the others step once per epoch (`update_on_epoch`; `plateau` steps on
  `trainer.training_metric`, default `valid_loss`, or `train_loss` with `skip_validation`).
- **Preflight** (`credit/trainers/preflight.py`): before the first epoch, rank 0 checks DataLoader startup
  and runs a synthetic forward/backward/optimizer step to measure peak GPU memory. `fit` skips the GPU
  check for DDP/FSDP-wrapped or tensor/domain-parallel models.
- **Parallelism**: gen2 configures it with `trainer.parallelism` (`data: none|ddp|fsdp2`, `tensor`,
  `domain`); gen1 uses `trainer.mode`. `effective_mode(conf)` (`credit/trainers/utils.py`) resolves the
  mode used by the checkpoint and AMP code. Implementations live in `credit/parallel/` (`fsdp2.py`,
  `tensor_parallel.py`, `domain.py`); see `docs/source/Training.md` "Gen2 parallelism". CI covers some
  of this on CPU through multi-process `gloo` tests (`tests/test_fsdp2_parallel.py`,
  `tests/test_native_tp.py`, `tests/test_ring_crps.py`); GPU-only tests skip there, and NCCL/multi-node
  behavior is tested only in `tests/manual/`.

### Applications vs CLI vs top-level `applications/`

- `credit/applications/*.py` — the actual runnable scripts (`train_gen2.py`, `rollout_gen2.py`,
  `preprocess.py`, `rollout_realtime_gen2.py`, ...), each with a `main`/`main_cli`.
- Top-level `applications/*.py` — **symlinks** into `credit/applications/`, kept for direct-script
  invocation. Don't maintain logic in both places; edit the file under `credit/applications/`.
- `credit/cli/` — the `argparse`-based `credit` CLI; each subcommand (`_submit.py`, `_plot.py`, `_convert.py`,
  `_ask.py`) imports and dispatches to the corresponding `credit.applications.*` entrypoint.

### Config files

`config/` is split by generation: `config/gen_2/examples/` (current) and `config/gen_1/` (legacy, kept for
reference/reproducibility, including `arXiv_2024/` configs). Two gen2 references:
`example-end-to-end.yml` runs the full `credit preprocess` → `train` → `rollout` sequence out of the box;
`example-v2026.2.yml` is the fully annotated starter (the top-level `config/example-v2026.2.yml` is a
symlink to it). Top-level YAML keys: `save_loc`, `seed`, `data`, `validation_data` (or legacy `data_valid`),
`preblocks`, `postblocks`, `trainer`, `model`, `loss`, `inference` (gen2 rollout; `predict` is the gen1 /
`credit realtime` block), `pbs`. See `config/README.md` and `docs/source/config.md` for the full reference.

## Docs

Full docs source is in `docs/source/*.md` (Sphinx + MyST + autoapi, published to readthedocs; toctree in
`docs/source/index.rst`). The sidebar is organized as:

- **Getting Started**: `quickstart.md`, `cli.md`
- **Generation 2 Components** (config order): `gen2_overview.md` (includes the Gen1-vs-Gen2 explainer),
  `Datasets.md`, `Preblocks.md`, `postblocks_gen2.md`, `Models_gen2.md`, `Losses.md`, `Metrics.md`,
  `Custom.md` (custom objects)
- **Training and Inference**: `Training.md`, `tensorboard.md`, `Inference.md` (gen1 sections + the gen2
  `inference:` rollout schema), `Evaluation.md`, `Ensembles.md`, `EnsemblesInference.md`
- **Generation 1** (legacy): `installation.md`, `config.md`, `prepare_new_dataset.md`,
  `Model_Architectures.md`, `postblock.md`, `Losses_gen1.md`, `Training_gen1.md`

When changing config schema, registry entries, or CLI behavior, update the matching doc page. Docstrings
feed the autoapi reference — RST rules apply (e.g. a blank line before bullet lists), and violations
surface as sphinx-build errors on the generated `docs/source/api/` pages.

## Agent skills

Task-specific instructions for coding agents live in `.agents/skills/` (see `.agents/README.md`):
`credit-pr-review` (review a PR and verify each finding by running code) and `credit-issue-triage`.
Claude Code finds them through symlinks in `.claude/skills/`, and reads this file itself from version
2.1.281. Keep this the only project instructions file: a `CLAUDE.md`, `.claude/CLAUDE.md` or
`CLAUDE.local.md` in the working directory or any directory above it turns that off (a user-level
`~/.claude/CLAUDE.md` does not).

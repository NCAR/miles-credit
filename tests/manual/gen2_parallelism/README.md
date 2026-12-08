# V2 parallelism smoke matrix

Manual HPC smoke test for the gen2 (`trainer.parallelism`) parallelism stack:
FSDP2, domain, tensor, DDP, and their combinations. Each config trains 1 epoch /
5 batches with a tiny model, so a full sweep is a few minutes of GPU time.

These are **not** run by GitHub CI — they need a multi-GPU Derecho node, NCCL,
and the `credit-main-derecho` conda env.

## Run the whole matrix

Submit from the root of the checkout you want to test; the job imports `credit`
from that checkout (`REPO`, default `$PBS_O_WORKDIR`):

```bash
qsub -A ${PBS_ACCOUNT:?set PBS_ACCOUNT} tests/manual/gen2_parallelism/run_smoke.pbs
```

Results (per-phase PASS/FAIL + log tails) are written to
`/glade/derecho/scratch/$USER/tmp/v2parallel_smoke_logs/SUMMARY.txt` (`LOGDIR`),
with `<mode>.log`, `<mode>_killed.log`, `<mode>_midepoch.log`,
`<mode>_midepoch_check.txt` and `<mode>_resume.log` per mode. Every run's
`save_loc` is overridden to a directory under `LOGDIR`, so the configs'
own `save_loc` paths are not touched.

## Run a single mode by hand

```bash
torchrun --nnodes=1 --nproc-per-node=2 \
  --rdzv-backend=c10d --rdzv-endpoint=localhost:29500 \
  applications/train_gen2.py \
  -c tests/manual/gen2_parallelism/configs/smoke_v2parallel_fsdp2_derecho.yml
```

## Configs and the GPU count each mode needs

`world = tensor * domain * dp`. FSDP2 only shards when `dp > 1`; with `dp == 1`
it self-skips by design (a warning is logged) and the other dims still run.

**Legacy tensor parallelism is disabled**: `apply_tensor_parallel` raises on
`tensor > 1` for models without a native `_tp_plan` because the legacy
hand-rolled sharding slices fused projections across q/k/v boundaries and
lacks the backward all-reduce. The old `tp_*` configs (model type `wxformer`)
are kept as negative references but are not in the matrix.

**Native TP (issue #415)** is supported for `wxformer_column` via torch
`parallelize_module`. `CubedWXFormer` does NOT get this despite the naming
symmetry — it is not a subclass of `wxformer_column`; its per-face encoder
reuses `crossformer.py`'s conv-based Transformer/Attention, which declares
no `_tp_plan`. Its acceptance gate is its own run:

```bash
qsub -A ${PBS_ACCOUNT:?set PBS_ACCOUNT} tests/manual/gen2_parallelism/run_tp_parity.pbs
```

This trains `wxformer_column` twice on 4 GPUs with the same dp layout and
seed — tp=1 (nproc=2, dp=2) vs tp=2 (nproc=4, dp=2 x tp=2) — and gates on
identical loss trajectories (`check_parity.py`, exact first, then rtol=1e-4
to allow float32 reassociation in the rowwise all_reduce). The parity configs
set `use_spectral_norm: false` so every `_tp_plan` block actually shards:
spectral norm's power-iteration hook is incompatible with DTensor-sharded
weights, so TP skips any wrapped colwise/rowwise group (the block stays
replicated full-width, with a warning). With the default
`use_spectral_norm: true` ALL of `wxformer_column`'s transformer blocks are
wrapped, so TP shards nothing and warns loudly that it had no effect.

Every config trains **multistep** (`forecast_len: 2`), which exercises the
domain-parallel between-step gather (`gather_spatial` of `y_processed`) and
the rollout assembly in every mode. For each mode the matrix runs three phases:

1. **fresh**: train 1 epoch, save `checkpoint.pt`.
2. **midepoch**: the multi-rank gate for mid-epoch checkpoints (issue #514,
   `trainer.checkpoints_per_epoch`; unit-tested on CPU in
   `tests/test_mid_epoch_resume.py`). A **killed** run with
   `checkpoints_per_epoch: 5` (a save after every batch) in which every rank
   hard-exits right after the batch-3 save (`kill_after_mid_epoch_save.py`),
   then a run that reloads that checkpoint with `reload_epoch: true`. It gates
   on the resumed run logging `Resuming epoch 0 at batch 3` and on
   `check_mid_epoch_resume.py` matching its `train_loss`, `lr`, final weights and
   (in `fsdp2_ac`) EMA weights to the fresh run. The tolerance is rtol=1e-3
   (`RTOL`), not exact, to allow float differences from reloading state in a new
   launch; a wrong resume batch, LR or sample order diverges far beyond that.
3. **resume**: reload weights + optimizer + scaler + scheduler from the fresh
   run, train a second epoch.

Phases 2 and 3 prove the save/load plumbing stays in sync per parallelism mode
(FSDP2 DCP full-state APIs, domain rewritten keys, and the sharded EMA shadow,
which is enabled in `fsdp2_ac` via `use_ema: true`).

| Config | data | tensor | domain | GPUs to exercise fully |
|--------|------|--------|--------|------------------------|
| `smoke_v2parallel_ddp_derecho.yml`      | ddp   | 1 | 1 | 2 |
| `smoke_v2parallel_fsdp2_derecho.yml`    | fsdp2 | 1 | 1 | 2 |
| `smoke_v2parallel_fsdp2_ac_derecho.yml` | fsdp2 | 1 | 1 | 2 (+ activation checkpoint + EMA) |
| `smoke_v2parallel_domain_derecho.yml`   | ddp   | 1 | 2 | 4 (dp=2, domain=2) |
| `smoke_v2parallel_combo_derecho.yml`    | fsdp2 | 1 | 2 | 4 (dp=2, domain=2) |
| `smoke_v2parallel_ac_casper.yml`        | none  | 1 | 1 | 1 (Casper V100, activation checkpoint, single-process) |

`run_smoke.pbs` covers the 5 Derecho configs (3 phases each, 20 launches) on
a single 4-GPU node, plus a ddp-vs-domain parity gate. `run_smoke_2node.pbs`
runs the combo config on 8 GPUs / 2 nodes so FSDP2 shards across nodes. The
`ac_casper` config is the single-GPU Casper variant; run it on Casper with
plain `python` (no launcher) to exercise the single-process path.

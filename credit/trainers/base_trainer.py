"""
base_trainer.py
-------------------------------------------------------
Content:
    - EMATracker
    - BaseTrainer (abstract)
        - train_one_epoch  (abstract)
        - validate         (abstract)
        - fit
        - _save_checkpoint (internal)
"""

import gc
import logging
import math
import os
import random
import shutil
import time
from abc import ABC, abstractmethod
from collections import OrderedDict, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.amp import GradScaler
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from credit.distributed import select_device
from credit.models.checkpoint import TorchFSDPCheckpointIO, copy_checkpoint
from credit.models.spectral_norm_guard import install as install_sn_guard
from credit.scheduler import update_on_epoch
from credit.trainers.grad_clip import AdaptiveGradClipper
from credit.trainers.preflight import check_dataloader_startup, check_model_gpu_memory
from credit.trainers.utils import cleanup, effective_mode

try:
    from torch.utils.tensorboard import SummaryWriter as _SummaryWriter
except ImportError:
    _SummaryWriter = None

logger = logging.getLogger(__name__)


def _epoch_mean(name: str, values: list) -> float:
    """Mean of one results column over an epoch.

    Loss columns use a plain mean so a NaN loss still shows. Metric columns skip
    NaN batches: some metrics are undefined for some batches (R² for a constant
    target), and one such batch should not blank the whole epoch.
    """
    if "loss" in name:
        return float(np.mean(values))
    arr = np.asarray(values, dtype=float)
    finite = arr[~np.isnan(arr)]
    return float(finite.mean()) if finite.size else float("nan")


DEFAULT_DISPLAY_METRICS = ("rmse", "r2score", "bias")


def _atomic_save(*items: tuple[Any, str]) -> None:
    """torch.save each ``(obj, path)`` to a temp file, then rename them all into place.

    A killed job never leaves a truncated checkpoint. Files saved in one call
    (checkpoint.pt + checkpoint_ema.pt) are written first and renamed back to
    back, so a kill can only split the pair in the instant between two renames.
    """
    for obj, path in items:
        torch.save(obj, f"{path}.tmp")
    for _, path in items:
        os.replace(f"{path}.tmp", path)


def _checkpoint_position(ckpt: dict) -> tuple[Any, int]:
    """(epoch, batch_in_epoch) of a loaded checkpoint; batch 0 means end of epoch."""
    return ckpt.get("epoch"), int(ckpt.get("batch_in_epoch") or 0)


@dataclass
class _MidEpochResume:
    """Where a mid-epoch checkpoint left off, read from checkpoint.pt."""

    batch: int
    train_results: dict | None
    sampler_layout: dict | None
    rng_state: dict | None  # None keeps the startup seeds


class EMATracker:
    """Exponential moving average of model weights.

    Maintains a shadow copy of the model parameters:
        shadow = decay * shadow + (1 - decay) * param

    Uses adaptive decay so short runs are not dominated by initial random weights:
        effective_decay = min(max_decay, (1 + step) / (10 + step))

    This ramps from ~0.09 at step 0 to max_decay asymptotically, so validation
    always reflects recent training weights regardless of run length.

    Usage:
        ema = EMATracker(model, decay=0.9999)
        # after each optimizer.step():
        ema.update(model)
        # before validation:
        ema.swap(model)   # model now holds EMA weights
        ...validate...
        ema.swap(model)   # restore training weights

    Typical max_decay: 0.9999 for long runs, 0.999 for short runs.
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.step = 0
        # Keep a reference for the sharded (FSDP2/DTensor) path: gathering the
        # full shadow at save time and re-sharding on load need the live
        # params' mesh/placements.
        self._model = model
        # shadow lives on CPU to save GPU memory
        self.shadow: OrderedDict = OrderedDict()
        state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
        # FSDP2 state dicts hold DTensors. EMA is elementwise, so each rank
        # EMAs its own LOCAL shard — mathematically identical to EMA of the
        # full weights, with zero extra communication per step. The full
        # shadow is only materialized at save time (state_dict gathers) and
        # re-sharded on load.
        self._sharded = any(hasattr(v, "to_local") for v in state.values())
        for k, v in state.items():
            if self._is_spectral_norm_buffer(k, state):
                continue  # power-iteration vectors must not be EMA-averaged
            self.shadow[k] = self._local(v).detach().float().cpu().clone()

    @staticmethod
    def _local(v: torch.Tensor) -> torch.Tensor:
        """Return the local shard of a DTensor (a view of its storage), else v."""
        return v.to_local() if hasattr(v, "to_local") else v

    @staticmethod
    def _is_spectral_norm_buffer(key: str, state: dict) -> bool:
        # nn.utils.spectral_norm stores weight_u / weight_v alongside weight_orig.
        # Averaging these vectors destroys the power-iteration convergence and causes
        # sigma = u^T W v → 0 in eval mode → weight explodes.
        if key.endswith(("_u", "_v")):
            orig_key = key[:-2] + "_orig"
            return orig_key in state
        return False

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        self.step += 1
        effective_decay = min(self.decay, (1 + self.step) / (10 + self.step))
        state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
        for k, v in state.items():
            if k not in self.shadow:
                continue  # spectral norm buffers are excluded
            self.shadow[k].mul_(effective_decay).add_(
                self._local(v).detach().float().cpu(), alpha=1.0 - effective_decay
            )

    @torch.no_grad()
    def swap(self, model: torch.nn.Module):
        """Swap model weights with EMA shadow weights (and vice-versa)."""
        state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
        if self._sharded:
            # DTensor locals are views of the live param storage — copy in
            # place per shard; no load_state_dict round trip needed (or valid).
            for k in self.shadow:
                live = self._local(state[k])
                tmp = live.detach().clone()
                live.copy_(self.shadow[k].to(device=live.device, dtype=live.dtype))
                self.shadow[k] = tmp.float().cpu()
            return
        device = next(iter(state.values())).device
        dtype = next(iter(state.values())).dtype
        for k in self.shadow:
            tmp = state[k].clone()
            state[k].copy_(self.shadow[k].to(device=device, dtype=dtype))
            self.shadow[k] = tmp.float().cpu()
        if hasattr(model, "module"):
            model.module.load_state_dict(state)
        else:
            model.load_state_dict(state)

    def state_dict(self):
        """Return the EMA state with a FULL (unsharded) shadow.

        In the sharded (FSDP2) case this gathers each shard into the full
        tensor via the live param's mesh/placements — it is a COLLECTIVE and
        must be called on every rank (rank 0 then saves). The saved format is
        identical to the non-sharded one, so rollout/inference and non-FSDP2
        resume load it unchanged.
        """
        if not self._sharded:
            return {"shadow": self.shadow, "decay": self.decay, "step": self.step}

        from torch.distributed.tensor import DTensor

        model = self._model
        state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
        full = OrderedDict()
        for k, shard in self.shadow.items():
            live = state[k]
            if isinstance(live, DTensor):
                # Explicit shape/stride: from_local otherwise INFERS the global
                # shape as local x world_size, which is wrong for unevenly
                # sharded params (FSDP2 pads dim-0 shards, so ranks hold
                # different local sizes) — ranks then disagree on the
                # all_gather size and deadlock.
                d = DTensor.from_local(
                    shard.to(device=live.device, dtype=torch.float32),
                    device_mesh=live.device_mesh,
                    placements=live.placements,
                    shape=live.shape,
                    stride=live.stride(),
                )
                full[k] = d.full_tensor().cpu()
            else:
                full[k] = shard
        return {"shadow": full, "decay": self.decay, "step": self.step}

    def load_state_dict(self, d):
        self.decay = d["decay"]
        self.shadow = d["shadow"]
        self.step = d.get("step", 0)
        if self._sharded:
            # Checkpoint holds the FULL shadow; slice each tensor back to this
            # rank's shard using the live param's mesh/placements.
            from torch.distributed.tensor import DTensor, distribute_tensor

            model = self._model
            state = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            resharded = OrderedDict()
            for k, full in self.shadow.items():
                live = state.get(k)
                if isinstance(live, DTensor):
                    d_t = distribute_tensor(
                        full.to(device=live.device, dtype=torch.float32),
                        device_mesh=live.device_mesh,
                        placements=live.placements,
                    )
                    resharded[k] = d_t.to_local().detach().float().cpu().clone()
                else:
                    resharded[k] = full
            self.shadow = resharded
        # Checkpoints saved before the _is_spectral_norm_buffer filter was added
        # (pre-2026-05-15) may have EMA-averaged weight_u / weight_v in the shadow.
        # Averaged unit vectors are not unit vectors, so sigma = u^T W v becomes
        # wrong in eval mode and causes val loss to explode on resume.  Strip them.
        stale = [k for k in self.shadow if self._is_spectral_norm_buffer(k, self.shadow)]
        for k in stale:
            del self.shadow[k]
        if stale:
            logger.warning(
                "EMA shadow contained %d spectral-norm buffer(s) (%s…) — stripped on load. "
                "This checkpoint was saved before the spectral-norm filter was added; "
                "resume will proceed correctly with the current code.",
                len(stale),
                stale[0],
            )


class BaseTrainer(ABC):
    # Subclasses whose train_one_epoch() saves and resumes mid-epoch checkpoints
    # (trainer.checkpoints_per_epoch) set this to True.
    supports_mid_epoch_checkpoints: bool = False

    def __init__(self, model: torch.nn.Module, rank: int, conf: dict[str, Any]):
        """
        Abstract base class for training and validating machine learning models.

        Extracts all trainer and model settings from conf at construction time so
        that fit(), train_one_epoch(), and validate() have clean, minimal signatures.

        Args:
            model: The (possibly DDP/FSDP-wrapped) model to train.
            rank: Global rank of this process (0 for non-distributed).
            conf: Full configuration dict loaded from YAML.
        """
        super().__init__()
        self.model = model
        self.rank = rank
        self.device = select_device(rank)

        # Store full conf for subclass method bodies that still need it
        self.conf = conf

        # ---- Extract all trainer settings ----
        trainer_conf = conf["trainer"]
        self.save_loc = os.path.expandvars(conf["save_loc"])
        # Gen2: the parallelism block is the sole source of truth (a stale
        # trainer.mode key is ignored). V1 configs keep using trainer.mode.
        _p = trainer_conf.get("parallelism", {})
        self.mode = effective_mode(conf)
        # is_initialized: single-process runs of a distributed config (no
        # launcher, world_size 1) have no process group — collectives must be
        # skipped or they raise.
        self.distributed = (
            self.mode in ("fsdp", "ddp", "fsdp2", "domain_parallel", "fsdp+domain_parallel")
            or int(_p.get("domain", 1)) > 1
            or int(_p.get("tensor", 1)) > 1
        ) and (torch.distributed.is_available() and torch.distributed.is_initialized())
        self.epochs = trainer_conf.get("epochs", 1)
        self.start_epoch = trainer_conf.get("start_epoch", 0)
        # Internal: set by load_model_states_and_optimizer() from a mid-epoch
        # checkpoint.pt (reload_epoch: True). Not meant to be set by hand.
        self.resume_at_batch = int(trainer_conf.get("resume_at_batch", 0) or 0)
        self.checkpoints_per_epoch = int(trainer_conf.get("checkpoints_per_epoch", 0) or 0)
        if self.checkpoints_per_epoch < 0:
            raise ValueError(f"trainer.checkpoints_per_epoch must be >= 0, got {self.checkpoints_per_epoch}")
        if self.checkpoints_per_epoch and not self.supports_mid_epoch_checkpoints:
            logger.warning(
                f"trainer.checkpoints_per_epoch={self.checkpoints_per_epoch} is ignored: {type(self).__name__} "
                "only saves at the end of each epoch (mid-epoch checkpoints are gen2-only)."
            )
            self.checkpoints_per_epoch = 0
        if self.checkpoints_per_epoch and self.mode == "fsdp":
            raise ValueError(
                "trainer.checkpoints_per_epoch is not supported with legacy FSDP (trainer.mode: fsdp): its "
                "checkpoint is three files overwritten in place, so a job killed mid-save can leave weights that "
                "don't match the saved batch. Use trainer.parallelism.data: fsdp2, or set checkpoints_per_epoch: 0."
            )
        self.skip_validation = trainer_conf.get("skip_validation", False)
        self.load_weights = trainer_conf.get("load_weights", False)
        self.use_scheduler = trainer_conf.get("use_scheduler", True)
        self.scheduler_type = trainer_conf.get("scheduler", {}).get("scheduler_type", "")
        self.amp = trainer_conf.get("amp", True)
        self.grad_max_norm = trainer_conf.get("grad_max_norm", 0.0)
        self.batches_per_epoch = trainer_conf.get("batches_per_epoch", 0)
        self.valid_batches_per_epoch = trainer_conf.get("valid_batches_per_epoch", 0)
        self.ensemble_size = trainer_conf.get("ensemble_size", 1)
        self.save_best_weights = trainer_conf.get("save_best_weights", True)
        self.save_backup_weights = trainer_conf.get("save_backup_weights", True)
        self.stopping_patience = trainer_conf.get("stopping_patience", 100)
        self.save_every_epoch = trainer_conf.get("save_every_epoch", False)
        self.stop_after_epoch = trainer_conf.get("stop_after_epoch", False)
        # num_epoch caps how many additional epochs run from start_epoch.
        # Defaults to a large sentinel so `epochs` is the effective limit when
        # num_epoch is not set in the config.
        self.num_epoch = trainer_conf.get("num_epoch", int(1e8))
        # True (default): log every per-variable metric column alongside the
        # combined aggregates. A list restricts per-variable columns to matching
        # variable names; False or [] logs the combined aggregates only.
        self.save_metric_vars = trainer_conf.get("save_metric_vars", True)
        self.train_one_epoch_mode = trainer_conf.get("train_one_epoch", False)

        metrics_conf = conf.get("metrics") or {}
        if metrics_conf.get("type") == "combined":
            configured_metrics = (metrics_conf.get("args") or {}).get("metrics") or {}
            self.display_metrics = tuple(configured_metrics)
        elif metrics_conf.get("type"):
            self.display_metrics = (metrics_conf["type"],)
        else:
            self.display_metrics = DEFAULT_DISPLAY_METRICS

        training_metric = trainer_conf.get("training_metric", "train_loss" if self.skip_validation else "valid_loss")
        self.training_metric = training_metric
        direction = trainer_conf.get("training_metric_direction", "min")
        self.direction = min if direction == "min" else max

        logger.info(f"Training metric: {self.training_metric} (direction: {'min' if self.direction is min else 'max'})")

        # ---- Spectral-norm guard (#576) ----
        # Swap every nn.utils.spectral_norm hook for a fail-safe one (credit/models/spectral_norm_guard.py) once,
        # here, so every model and parallel mode gets it without per-model changes; names, buffers and the
        # checkpoint format are unchanged. On by default; trainer.sn_guard: false turns it off.
        self.sn_guard = install_sn_guard(self.model, conf, rank)

        # ---- EMA setup ----
        # FSDP2 is supported: EMATracker detects DTensor state and EMAs each
        # rank's local shard (elementwise, so identical to full-weight EMA);
        # the full shadow is gathered only at save and re-sharded on load.
        use_ema = trainer_conf.get("use_ema", False)
        if use_ema:
            ema_decay = trainer_conf.get("ema_decay", 0.9999)
            self.ema: EMATracker | None = EMATracker(self.model, decay=ema_decay)
            ema_path = os.path.join(self.save_loc, "checkpoint_ema.pt")
            if self.load_weights and os.path.exists(ema_path):
                ema_ckpt = torch.load(ema_path, map_location="cpu", weights_only=False)
                self.ema.load_state_dict(ema_ckpt["model_state_dict"])
                logger.info(f"Resumed EMA from {ema_path} (step {self.ema.step})")
                self._warn_if_ema_mismatch(ema_ckpt)
            else:
                logger.info(f"EMA enabled (decay={ema_decay})")
        else:
            self.ema = None
        logger.info(f"Grad-max-norm: {self.grad_max_norm}")
        # 'dynamic' = clip to a multiple of the recent typical grad norm (see
        # credit.trainers.grad_clip); its EMA is resumed with the weights.
        self.grad_clipper = None
        if self.grad_max_norm == "dynamic":
            # Plain grads are one identical copy per rank under DDP / domain
            # parallelism; FSDP shards them. Tensor parallelism mixes the two.
            no_tp = int(_p.get("tensor", 1)) == 1
            replicated = self.mode in ("ddp", "none") and no_tp
            self.grad_clipper = AdaptiveGradClipper.from_config(
                trainer_conf,
                replicated_grads=replicated,
                world_invariant=replicated or (self.mode in ("fsdp", "fsdp2") and no_tp),
            )
            if self.load_weights and self.grad_clipper.load(self.save_loc):
                logger.info(f"Resumed dynamic grad clipping state (step {self.grad_clipper.steps})")

        # ---- TensorBoard setup ----
        use_tb = trainer_conf.get("use_tensorboard", False)
        if use_tb and self.rank == 0:
            if _SummaryWriter is None:
                logger.warning(
                    "use_tensorboard=True but torch.utils.tensorboard is not available. "
                    "Install tensorboard: pip install tensorboard"
                )
                self.tb_writer = None
            else:
                tb_dir = os.path.join(self.save_loc, "tensorboard")
                self.tb_writer = _SummaryWriter(log_dir=tb_dir)
                logger.info(f"TensorBoard log dir: {tb_dir}")
                logger.info(f"View with: tensorboard --logdir {tb_dir}")
        else:
            self.tb_writer = None

        # ---- Mid-epoch resume state ----
        # Set by _restore_resume_state(), consumed once by the next train_one_epoch().
        self._pending_resume: _MidEpochResume | None = None
        # fit() turns this off for trial runs; True so direct train_one_epoch() calls still save.
        self._save_mid_epoch = True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _model_state_dict(model: torch.nn.Module) -> dict:
        """Return state dict, unwrapping DDP .module wrapper if present."""
        return model.module.state_dict() if hasattr(model, "module") else model.state_dict()

    @staticmethod
    def _load_model_state_dict(model: torch.nn.Module, state_dict: dict) -> None:
        """Load state dict, unwrapping DDP .module wrapper if present."""
        if hasattr(model, "module"):
            model.module.load_state_dict(state_dict)
        else:
            model.load_state_dict(state_dict)

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def train_one_epoch(
        self,
        epoch: int,
        trainloader: DataLoader,
        optimizer: Optimizer,
        criterion: torch.nn.Module,
        scaler: GradScaler,
        scheduler: LRScheduler,
        metrics: dict[str, Any],
    ) -> dict[str, float]:
        raise NotImplementedError

    @abstractmethod
    def validate(
        self,
        epoch: int,
        valid_loader: DataLoader,
        criterion: torch.nn.Module,
        metrics: dict[str, Any],
    ) -> dict[str, float]:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Progress logging
    # ------------------------------------------------------------------

    def _log_batch_progress(
        self,
        epoch: int,
        results_dict: dict,
        optimizer: Optimizer | None,
        pbar,
        phase: str = "train",
        show_metrics: bool = True,
    ) -> None:
        """Update a tqdm progress bar with rolling-mean batch metrics."""
        parts = [f"Epoch: {epoch}"]
        keys = [f"{phase}_loss"]
        if show_metrics:
            keys.extend(f"{phase}_{name}" for name in self.display_metrics)
        for key in keys:
            if results_dict.get(key):
                parts.append(f"{key}: {_epoch_mean(key, results_dict[key]):.6f}")
        if results_dict.get(f"{phase}_std"):
            parts.append(f"{phase}_std: {np.mean(results_dict[f'{phase}_std']):.6f}")
        if phase == "train":
            parts.append(f"lr: {optimizer.param_groups[0]['lr']:.12f}")
        if self.rank == 0:
            pbar.update(1)
            pbar.set_description(" ".join(parts))

    def _log_epoch_metrics(self, epoch: int, results_dict: dict, phase: str = "valid") -> None:
        """Log aggregate metrics after a train or validation epoch."""
        parts = [f"Epoch {epoch} {phase} metrics"]
        for name in self.display_metrics:
            values = results_dict.get(f"{phase}_{name}")
            if values:
                parts.append(f"{phase}_{name}: {np.mean(values):.6f}")
        if len(parts) > 1 and self.rank == 0:
            logger.info("%s", " ".join(parts))

    def _select_log_metric_names(self, train_results: dict, valid_results: dict) -> list:
        """Choose which metric columns are written to training_log.csv/TensorBoard.

        Names are phase-agnostic (``train_``/``valid_`` prefix stripped); fit()
        writes each as ``train_<name>`` / ``valid_<name>`` where present. The
        combined aggregates (loss, the display metrics, forecast/history len)
        are always included. Per-variable columns (``rmse/ERA5/...``,
        ``loss_var/...``) follow ``trainer.save_metric_vars``:

          - ``True`` (default): every per-variable column.
          - list of variable names: only per-variable columns whose key contains
            one of the names.
          - ``False`` or ``[]``: combined aggregates only.
        """
        required_metrics = ["loss", *self.display_metrics, "forecast_len", "history_len"]
        if getattr(self, "sn_guard", None) is not None:
            required_metrics += ["sn_recoveries", "sn_reinits"]

        # Union across phases so validation-only keys are not dropped.
        all_names = list(
            dict.fromkeys(
                key.removeprefix(prefix)
                for prefix, results in (("train_", train_results), ("valid_", valid_results))
                for key in results
                if key.startswith(prefix)
            )
        )
        if isinstance(self.save_metric_vars, list):
            names = (
                [name for name in all_names if any(var in name for var in self.save_metric_vars)]
                if self.save_metric_vars
                else []
            )
        elif self.save_metric_vars:
            names = all_names
        else:
            names = []
        return list(dict.fromkeys(names + required_metrics))  # preserves order; set() randomizes column order

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _mid_epoch_checkpoint_interval(self, batches_per_epoch: int, grad_accum_every: int = 1) -> int:
        """Batches between mid-epoch checkpoints, or 0 if disabled.

        k checkpoints per epoch includes the end-of-epoch one. Rounded up to a
        multiple of grad_accum_every so saves never split an accumulation.
        """
        if self.checkpoints_per_epoch <= 0:
            return 0
        n = math.ceil(batches_per_epoch / self.checkpoints_per_epoch)
        return math.ceil(n / grad_accum_every) * grad_accum_every

    @staticmethod
    def _rescale_start_batch(start_batch: int, saved_layout: dict | None, layout: dict) -> int:
        """Map a saved per-rank batch position onto the current sampler layout.

        On a replica-count or batch-size change, skips the same number of global
        samples; the remaining order then only approximates an uninterrupted run.
        """
        if not saved_layout or None in saved_layout.values() or None in layout.values() or saved_layout == layout:
            return start_batch
        samples_seen = start_batch * saved_layout["batch_size"] * saved_layout["num_replicas"]
        rescaled = samples_seen // (layout["batch_size"] * layout["num_replicas"])
        logger.warning(
            f"Sampler layout changed since the checkpoint ({saved_layout} -> {layout}); resuming at batch "
            f"{rescaled} instead of {start_batch}. The rest of this epoch's sample order will not match "
            "an uninterrupted run exactly."
        )
        return rescaled

    @staticmethod
    def _gather_rng_states() -> list[dict]:
        """Every rank's host + device RNG states, indexed by rank. Collective: all ranks must call it.

        The numpy key is stored as a tensor so checkpoint.pt stays loadable with weights_only=True.
        """
        np_kind, np_key, np_pos, np_has_gauss, np_gauss = np.random.get_state()
        state = {
            "python": random.getstate(),
            "numpy": (np_kind, torch.from_numpy(np_key.astype(np.int64)), np_pos, np_has_gauss, np_gauss),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        }
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            states = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(states, state)
            return states
        return [state]

    def _restore_resume_state(self, start_epoch: int) -> None:
        """Restore RNG states and partial-epoch metrics from checkpoint.pt.

        No-op unless the checkpoint matches this run's resume position.
        """
        path = os.path.join(self.save_loc, "checkpoint.pt")
        if not (self.load_weights and os.path.exists(path)):
            return
        # mmap: only the small resume fields are read, not the model/optimizer tensors.
        ckpt = torch.load(path, map_location="cpu", mmap=True)
        saved_epoch, saved_batch = _checkpoint_position(ckpt)
        expected_epoch = start_epoch if self.resume_at_batch > 0 else start_epoch - 1
        if saved_epoch != expected_epoch or saved_batch != self.resume_at_batch:
            if self.resume_at_batch > 0:
                logger.warning(
                    f"trainer.resume_at_batch={self.resume_at_batch} (epoch {start_epoch}) does not match "
                    f"checkpoint.pt (epoch {saved_epoch}, batch {saved_batch}); epoch {start_epoch} "
                    "restarts from batch 0."
                )
            return

        rng_states = ckpt.get("rng_states")
        world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        rng_state = None
        if rng_states and len(rng_states) != world_size:
            logger.warning(
                f"Checkpoint RNG states are for {len(rng_states)} rank(s) but this run has {world_size}; "
                "keeping the startup seeds (dropout/noise streams will differ from an uninterrupted run)."
            )
        elif rng_states:
            rng_state = rng_states[self.rank]

        if self.resume_at_batch > 0:
            # A mid-epoch snapshot was taken after that epoch's DataLoader
            # iterator drew its base seed from the global RNG, so
            # train_one_epoch applies rng_state once its own iterator exists.
            self._pending_resume = _MidEpochResume(
                batch=self.resume_at_batch,
                train_results=ckpt.get("train_results"),
                sampler_layout=ckpt.get("sampler_layout"),
                rng_state=rng_state,
            )
        elif rng_state is not None:
            self._set_rng_state(rng_state)

    def _warn_if_ema_mismatch(self, ema_ckpt: dict) -> None:
        """Warn when checkpoint_ema.pt was saved at a different point than checkpoint.pt.

        The two are renamed into place back to back, so a job killed in between
        can pair new weights with the previous save's EMA.
        """
        path = os.path.join(self.save_loc, "checkpoint.pt")
        if not os.path.exists(path):
            return
        # mmap: only the position fields are read, not the model/optimizer tensors.
        ckpt = torch.load(path, map_location="cpu", mmap=True)
        ema_pos, ckpt_pos = _checkpoint_position(ema_ckpt), _checkpoint_position(ckpt)
        if ema_pos != ckpt_pos:
            logger.warning(
                f"checkpoint_ema.pt (epoch {ema_pos[0]}, batch {ema_pos[1]}) does not match checkpoint.pt "
                f"(epoch {ckpt_pos[0]}, batch {ckpt_pos[1]}); the EMA weights lag or lead the model "
                "(likely a job killed between the two writes)."
            )

    @staticmethod
    def _set_rng_state(state: dict) -> None:
        """Inverse of one rank's entry from _gather_rng_states()."""
        py_version, py_internal, py_gauss = state["python"]
        random.setstate((py_version, tuple(py_internal), py_gauss))
        np_kind, np_key, np_pos, np_has_gauss, np_gauss = state["numpy"]
        np.random.set_state((np_kind, np_key.numpy().astype(np.uint64), np_pos, np_has_gauss, np_gauss))
        torch.set_rng_state(state["torch"])
        if state["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda"])
        logger.info("Restored RNG states from checkpoint")

    def _save_checkpoint(
        self,
        epoch: int,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        scaler: GradScaler,
        resume_state: dict | None = None,
    ) -> None:
        """Save model, optimizer, scheduler, and scaler state.

        Mid-epoch saves pass ``resume_state`` (``batch_in_epoch``, ``train_results``,
        ``sampler_layout``), stored at the top level of checkpoint.pt.
        """
        # Includes the collective gathers, which dominate under FSDP2 / tensor parallel.
        t0 = time.perf_counter()
        resume_state = resume_state or {}
        mid_epoch = int(resume_state.get("batch_in_epoch") or 0) > 0
        resume_fields = {"batch_in_epoch": 0, **resume_state, "rng_states": self._gather_rng_states()}
        _p_save = self.conf.get("trainer", {}).get("parallelism", {})
        _tp_native = getattr(getattr(self, "_raw_model", None), "_tp_native", False)
        if int(_p_save.get("tensor", 1)) > 1 and not (_tp_native and self.mode == "fsdp2"):
            logger.warning(
                "Checkpointing with tensor parallelism (tensor > 1) saves only this "
                "rank's TP shards under rewritten keys — the checkpoint will NOT be "
                "loadable into an unsharded model, and resume will refuse it. This "
                "warn-on-save / raise-on-resume asymmetry is deliberate: legacy TP is "
                "experimental (issue #415) and raising here would kill the run at "
                "its first checkpoint. (Native DTensor TP with data: fsdp2 saves "
                "full state via the DCP APIs and does not hit this.)"
            )
        if int(_p_save.get("domain", 1)) > 1:
            logger.warning(
                "Checkpointing with domain parallelism saves full weights but under "
                "rewritten keys (DomainParallelConv2d inserts '.conv'/'.norm' "
                "segments). Resume under the same domain config works; loading into "
                "an unwrapped model (rollout/inference, domain=1) will raise on the "
                "unexpected keys until the checkpoint is remapped."
            )
        sched_state = scheduler.state_dict() if self.use_scheduler and scheduler is not None else None
        if self.grad_clipper is not None and self.rank == 0:
            self.grad_clipper.save(self.save_loc)

        if self.mode == "fsdp2":
            from credit.parallel.fsdp2 import fsdp2_optimizer_state_dict, fsdp2_state_dict

            # FSDP2: all ranks gather full (unsharded) state dicts, rank 0 saves.
            # The optimizer state must also be gathered — a raw
            # optimizer.state_dict() holds only this rank's DTensor shards, so
            # saving it from rank 0 silently drops every other rank's state.
            logger.info(f"Saving FSDP2 checkpoint to {self.save_loc}")
            model_sd = fsdp2_state_dict(self.model)
            optim_sd = fsdp2_optimizer_state_dict(self.model, optimizer)
            # EMA state_dict gathers the full shadow — collective, all ranks.
            ema_sd = self.ema.state_dict() if self.ema is not None else None
            if self.rank == 0:
                state_dict = {
                    "epoch": epoch,
                    "model_state_dict": model_sd,
                    "optimizer_state_dict": optim_sd,
                    "scheduler_state_dict": sched_state,
                    "scaler_state_dict": scaler.state_dict(),
                    **resume_fields,
                }
                files = [(state_dict, os.path.join(self.save_loc, "checkpoint.pt"))]
                if ema_sd is not None:
                    files.append(
                        (
                            {
                                "epoch": epoch,
                                "batch_in_epoch": resume_fields["batch_in_epoch"],
                                "model_state_dict": ema_sd,
                            },
                            os.path.join(self.save_loc, "checkpoint_ema.pt"),
                        )
                    )
                _atomic_save(*files)
                if self.save_every_epoch and not mid_epoch:
                    copy_checkpoint(os.path.join(self.save_loc, "checkpoint.pt"), epoch)
        elif self.mode != "fsdp":
            if self.rank == 0:
                logger.info(f"Saving checkpoint to {self.save_loc}")
                state_dict = {
                    "epoch": epoch,
                    "model_state_dict": self._model_state_dict(self.model),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": sched_state,
                    "scaler_state_dict": scaler.state_dict(),
                    **resume_fields,
                }
                files = [(state_dict, os.path.join(self.save_loc, "checkpoint.pt"))]
                if self.ema is not None:
                    ema_state = {
                        "epoch": epoch,
                        "batch_in_epoch": resume_fields["batch_in_epoch"],
                        "model_state_dict": self.ema.state_dict(),
                    }
                    files.append((ema_state, os.path.join(self.save_loc, "checkpoint_ema.pt")))
                _atomic_save(*files)

                if self.save_every_epoch and not mid_epoch:
                    copy_checkpoint(os.path.join(self.save_loc, "checkpoint.pt"), epoch)
        else:
            logger.info(f"Saving FSDP checkpoint to {self.save_loc}")
            checkpoint_io = TorchFSDPCheckpointIO()
            checkpoint_io.save_unsharded_model(
                self.model,
                os.path.join(self.save_loc, "model_checkpoint.pt"),
                gather_dtensor=True,
                use_safetensors=False,
                rank=self.rank,
            )
            checkpoint_io.save_unsharded_optimizer(
                optimizer,
                os.path.join(self.save_loc, "optimizer_checkpoint.pt"),
                gather_dtensor=True,
                rank=self.rank,
            )
            state_dict = {
                "epoch": epoch,
                "scheduler_state_dict": sched_state,
                "scaler_state_dict": scaler.state_dict(),
                **resume_fields,
            }
            torch.save(state_dict, os.path.join(self.save_loc, "checkpoint.pt"))
            if self.save_every_epoch and not mid_epoch:
                copy_checkpoint(os.path.join(self.save_loc, "model_checkpoint.pt"), epoch)

        if self.rank == 0:
            where = f"batch {resume_fields['batch_in_epoch']}" if mid_epoch else "end"
            logger.info(f"Checkpoint saved (epoch {epoch}, {where}) in {time.perf_counter() - t0:.1f}s")

    # ------------------------------------------------------------------
    # Main training loop
    # ------------------------------------------------------------------

    def fit(
        self,
        conf: dict[str, Any],
        train_loader: DataLoader,
        valid_loader: DataLoader,
        optimizer: Optimizer,
        train_criterion: torch.nn.Module,
        valid_criterion: torch.nn.Module,
        scaler: GradScaler,
        scheduler: LRScheduler,
        metrics: dict[str, Any],
        rollout_scheduler: Callable | None = None,
        trial: bool = False,
    ) -> dict[str, Any]:
        """
        Run the full training loop.

        Args:
            conf: Full configuration dict (passed through to train_one_epoch/validate
                  for data-related settings; trainer settings are accessed via self).
            train_loader, valid_loader: DataLoaders.
            optimizer, train_criterion, valid_criterion, scaler, scheduler, metrics:
                Training objects.
            rollout_scheduler: Optional callable to schedule rollout probability.
            trial: Optuna trial object, or False.

        Returns:
            dict with the best epoch's results.
        """
        os.makedirs(self.save_loc, exist_ok=True)

        start_epoch = self.start_epoch
        epochs = self.epochs

        # Reload results log if resuming from a checkpoint
        results_dict: dict[str, list] = defaultdict(list)
        log_path = os.path.join(self.save_loc, "training_log.csv")
        if start_epoch > 0 and self.load_weights and os.path.exists(log_path):
            saved = pd.read_csv(log_path)
            for key in saved.columns:
                if key == "index":
                    continue
                results_dict[key] = list(saved[key])

        # train_one_epoch mode: run exactly one more epoch
        if self.train_one_epoch_mode:
            if results_dict:
                start_epoch = len(results_dict.get("epoch", []))
            epochs = start_epoch + 1

        # Cap total epochs by num_epoch
        epoch_limit = min(epochs, start_epoch + self.num_epoch)

        # Some datasets (e.g. ERA5_MultiStep_Batcher) need set_epoch called before
        # __getitem__ is accessible; initialize here so preflight doesn't crash.
        if hasattr(train_loader.dataset, "set_epoch"):
            train_loader.dataset.set_epoch(start_epoch)

        # Preflight: check DataLoader memory and first-batch latency (rank-0 only)
        timeout_s = conf.get("trainer", {}).get("dataloader_timeout_s", 300)
        check_dataloader_startup(conf, train_loader, rank=self.rank, timeout_s=timeout_s)
        if self.distributed and torch.distributed.is_initialized():
            torch.distributed.barrier()

        # Preflight: synthetic forward/backward/optimizer step to measure peak VRAM.
        # Only safe on an unwrapped model. Sharded modes (fsdp/fsdp2/tensor/domain)
        # would hang on collectives, and a DDP-wrapped model's parameters carry
        # reducer autograd hooks: a rank-0-only backward advances rank 0's reducer
        # iteration state out-of-band, which deadlocks the next gradient sync
        # under static_graph (observed: gen2 ddp smoke hangs at step 2).
        _p_fit = conf.get("trainer", {}).get("parallelism", {})
        _wrapped = (
            self.mode in ("fsdp", "fsdp2")
            or int(_p_fit.get("tensor", 1)) > 1
            or int(_p_fit.get("domain", 1)) > 1
            or isinstance(self.model, torch.nn.parallel.DistributedDataParallel)
        )
        if _wrapped:
            logger.info("Skipping rank-local GPU memory preflight: model is wrapped/sharded for distributed training.")
        else:
            check_model_gpu_memory(conf, self.model, optimizer, rank=self.rank)

        # Re-sync all ranks after rank-0-only preflight before training begins
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()

        # After preflight, so its synthetic steps don't advance the restored RNG.
        self._save_mid_epoch = not trial
        self._restore_resume_state(start_epoch)

        for epoch in range(start_epoch, epoch_limit):
            # Backup previous epoch's checkpoint
            if epoch > start_epoch and self.save_backup_weights and self.rank == 0:
                for fname in ("checkpoint.pt",):
                    src = os.path.join(self.save_loc, fname)
                    if os.path.exists(src):
                        shutil.copyfile(src, os.path.join(self.save_loc, f"backup_{fname}"))
                if self.mode == "fsdp":
                    for fname in ("model_checkpoint.pt", "optimizer_checkpoint.pt"):
                        src = os.path.join(self.save_loc, fname)
                        if os.path.exists(src):
                            shutil.copyfile(src, os.path.join(self.save_loc, f"backup_{fname}"))

            if any(h.level <= logging.INFO for h in logging.getLogger().handlers):
                tqdm.write(f"INFO:credit.trainers.base_trainer:Beginning epoch {epoch}")

            # Set epoch on sampler/dataset for reproducible distributed shuffling
            if hasattr(train_loader, "sampler") and hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            if hasattr(train_loader.dataset, "set_epoch"):
                train_loader.dataset.set_epoch(epoch)

            if not self.skip_validation:
                with torch.no_grad():
                    if hasattr(valid_loader, "sampler") and hasattr(valid_loader.sampler, "set_epoch"):
                        valid_loader.sampler.set_epoch(epoch)
                    if hasattr(valid_loader.dataset, "set_epoch"):
                        valid_loader.dataset.set_epoch(epoch)

            # ---- Train ----
            train_results = self.train_one_epoch(
                epoch, train_loader, optimizer, train_criterion, scaler, scheduler, metrics
            )

            # ---- Validate ----
            if self.skip_validation:
                valid_results = train_results
            else:
                if self.ema is not None:
                    self.ema.swap(self.model)
                valid_results = self.validate(epoch, valid_loader, valid_criterion, metrics)
                if self.ema is not None:
                    self.ema.swap(self.model)
                self._log_epoch_metrics(epoch, valid_results, phase="valid")

            # ---- Collect results ----
            results_dict["epoch"].append(epoch)

            names = self._select_log_metric_names(train_results, valid_results)

            for name in names:
                if f"train_{name}" in train_results:
                    results_dict[f"train_{name}"].append(_epoch_mean(name, train_results[f"train_{name}"]))
                if not self.skip_validation and f"valid_{name}" in valid_results:
                    results_dict[f"valid_{name}"].append(_epoch_mean(name, valid_results[f"valid_{name}"]))
            results_dict["lr"].append(optimizer.param_groups[0]["lr"])

            # Update scheduler (epoch-level)
            if self.use_scheduler and self.scheduler_type in update_on_epoch:
                if self.scheduler_type == "plateau":
                    scheduler.step(results_dict[self.training_metric][-1])
                else:
                    scheduler.step()

            # ---- Save training log ----
            max_len = max(len(lst) for lst in results_dict.values())
            padded = OrderedDict((k, [np.nan] * (max_len - len(v)) + v) for k, v in results_dict.items())
            df = pd.DataFrame.from_dict(padded).reset_index()
            column_order = [
                "index",
                "epoch",
                "train_history_len",
                "train_forecast_len",
                "valid_history_len",
                "valid_forecast_len",
                "train_loss",
                "valid_loss",
                "train_rmse",
                "valid_rmse",
                "train_r2score",
                "valid_r2score",
                "train_bias",
                "valid_bias",
                "train_acc",
                "valid_acc",
                "train_mae",
                "valid_mae",
            ]
            df = df[[c for c in column_order if c in df.columns] + [c for c in df.columns if c not in column_order]]
            if trial:
                trial_dir = os.path.join(self.save_loc, "trial_results")
                os.makedirs(trial_dir, exist_ok=True)
                df.to_csv(os.path.join(trial_dir, f"training_log_{trial.number}.csv"), index=False)
            else:
                df.to_csv(log_path, index=False)

            # ---- TensorBoard logging ----
            if self.tb_writer is not None:
                for key, vals in results_dict.items():
                    if key == "epoch" or not vals:
                        continue
                    val = vals[-1]
                    if np.isfinite(val):
                        # Group train_*/valid_* under "Loss/", "Acc/", etc.; others under "train/"
                        if key.startswith(("train_", "valid_")):
                            prefix, metric = key.split("_", 1)
                            tag = f"{metric}/{prefix}"
                        else:
                            tag = f"train/{key}"
                        self.tb_writer.add_scalar(tag, val, epoch)
                self.tb_writer.flush()

            # ---- Save checkpoint ----
            if not trial:
                self._save_checkpoint(epoch, optimizer, scheduler, scaler)

            torch.cuda.empty_cache()
            gc.collect()

            # ---- Best checkpoint / early stopping ----
            if not self.skip_validation and self.training_metric in results_dict:
                metric_history = results_dict[self.training_metric]
                best_val = self.direction(metric_history)
                best_idx = metric_history.index(best_val)
                best_epoch_actual = results_dict["epoch"][best_idx]
                offset = epoch - best_epoch_actual

                if offset == 0 and self.save_best_weights and self.rank == 0:
                    for fname in ("checkpoint.pt", "checkpoint_ema.pt"):
                        src = os.path.join(self.save_loc, fname)
                        if os.path.exists(src):
                            shutil.copyfile(src, os.path.join(self.save_loc, f"best_{fname}"))
                    if self.mode == "fsdp":
                        for fname in ("model_checkpoint.pt", "optimizer_checkpoint.pt"):
                            src = os.path.join(self.save_loc, fname)
                            if os.path.exists(src):
                                shutil.copyfile(src, os.path.join(self.save_loc, f"best_{fname}"))

                if offset >= self.stopping_patience:
                    logger.info(
                        f"Early stopping: best {self.training_metric} at epoch {best_epoch_actual}, "
                        f"current epoch {epoch}"
                    )
                    break

            if self.stop_after_epoch:
                break

        # Shut down DataLoader workers to avoid leaked semaphore warnings at exit
        for _loader in (train_loader, valid_loader):
            if _loader is not None:
                _loader._iterator = None
        del train_loader, valid_loader

        # Close TensorBoard writer
        if self.tb_writer is not None:
            self.tb_writer.close()

        # Return best epoch results
        if results_dict.get(self.training_metric):
            metric_history = results_dict[self.training_metric]
            best_idx = metric_history.index(self.direction(metric_history))
            result = {k: v[best_idx] for k, v in results_dict.items() if len(v) > best_idx}
        else:
            result = dict(results_dict)

        if self.distributed:
            cleanup()

        return result

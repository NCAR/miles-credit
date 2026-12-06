"""preflight.py
--------------
Pre-training checks that run before the epoch loop starts.

The goal is to catch silent hangs and OOM conditions early and emit
clear, actionable error messages rather than letting jobs hang on the
cluster for hours.

Public API
----------
estimate_dataloader_memory_gib(conf) -> float
    Pure function. Computes the expected peak DataLoader CPU RAM footprint
    from trainer and data config. No IO, fully testable.

check_dataloader_startup(conf, loader, rank, timeout_s) -> None
    Fetches one batch from *loader* with a timeout. Raises RuntimeError
    with a user-friendly message if the fetch hangs or if estimated
    memory looks dangerous.

check_model_gpu_memory(conf, model, optimizer, rank) -> None
    Runs a synthetic forward/backward/optimizer step and logs peak VRAM.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Any

from credit.datasets.gen_2.channel_utils import resolve_num_levels

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Memory estimation
# ---------------------------------------------------------------------------


def estimate_dataloader_memory_gib(conf: dict, validation: bool = False) -> float:
    """Estimate peak CPU RAM used by one process's DataLoader (GiB).

    Formula::

        buffered_batches × batch_size × sample_bytes

    where buffered_batches = workers × prefetch_factor + 1 (the batch the main
    process holds, or its pinned copy; 1 with no workers) and sample_bytes is
    H × W × channels × 4, i.e. **every value is assumed to be float32**
    (4 bytes) — the gen2 datasets emit float32 tensors. A sample is the first
    step of a forecast (the largest): its input holds the prognostic, static
    and dynamic_forcing channels over ``history_len`` steps, its target the
    prognostic and diagnostic channels at one step. Channels are summed over
    every data source. The workers / prefetch defaults match
    ``credit.trainers.utils.load_dataloader``.

    This is per process: a multi-GPU job runs one DataLoader per GPU.

    Args:
        conf: Full training config dict.
        validation: estimate the validation DataLoader instead: ``valid_thread_workers``
            / ``valid_batch_size``, with data from ``validation_data`` (whose
            ``source`` falls back to ``data``'s, as in ``load_dataset``).

    Returns:
        Estimated peak DataLoader RAM in GiB. Returns 0.0 if config is
        missing required keys (non-fatal — estimation is best-effort).
    """
    try:
        trainer_conf = conf.get("trainer", {})
        data_conf = conf.get("data", {})
        model_conf = conf.get("model", {})
        sources = data_conf.get("source", {})
        if validation:
            data_conf = conf.get("validation_data") or data_conf
            sources = data_conf.get("source") or sources

        total_ch = 0
        for src in sources.values():
            n_levels = resolve_num_levels(src, conf)
            # Resolved like BaseDataset._load_history_len: source first, then data block.
            history_len = src.get("history_len", data_conf.get("history_len", 1))
            channels = {}
            for field_type, group in (src.get("variables") or {}).items():
                group = group or {}
                channels[field_type] = len(group.get("vars_3D") or []) * n_levels + len(group.get("vars_2D") or [])
            n_input = sum(channels.get(t, 0) for t in ("prognostic", "static", "dynamic_forcing"))
            n_target = sum(channels.get(t, 0) for t in ("prognostic", "diagnostic"))
            total_ch += history_len * n_input + n_target

        if total_ch == 0:
            return 0.0

        H = model_conf.get("image_height", 721)
        W = model_conf.get("image_width", 1440)

        bytes_per_sample = H * W * total_ch * 4  # float32 4 bytes, input + target

        workers = trainer_conf.get("valid_thread_workers" if validation else "thread_workers", 4)
        prefetch = trainer_conf.get("prefetch_factor", 2)
        batch_size = trainer_conf.get("valid_batch_size" if validation else "train_batch_size", 1)
        buffered = workers * prefetch + 1 if workers > 0 else 1

        total_bytes = buffered * batch_size * bytes_per_sample
        return total_bytes / 2**30

    except Exception:
        return 0.0


def _available_ram_gib() -> float:
    """Return available system RAM in GiB, or 0 if psutil is not installed."""
    try:
        import psutil

        return psutil.virtual_memory().available / 2**30
    except ImportError:
        return 0.0


# ---------------------------------------------------------------------------
# First-batch timeout check
# ---------------------------------------------------------------------------


def _fetch_one_batch(loader):
    """Return the first batch from *loader*, or raise on error."""
    it = iter(loader)
    return next(it)


def check_dataloader_startup(
    conf: dict,
    loader,
    rank: int = 0,
    timeout_s: float = 300.0,
) -> None:
    """Run pre-training data loading checks (rank-0 only).

    1. Logs estimated DataLoader memory and warns if it looks dangerous.
    2. Attempts to fetch the first batch within *timeout_s* seconds.
       Raises RuntimeError with a clear, actionable message if it hangs.

    Args:
        conf:      Full training config dict.
        loader:    Training DataLoader.
        rank:      Global rank. Checks only run on rank 0.
        timeout_s: Seconds to wait for the first batch before failing.
    """
    if rank != 0:
        return

    trainer_conf = conf.get("trainer", {})
    workers = trainer_conf.get("thread_workers", 4)
    prefetch = trainer_conf.get("prefetch_factor", 2)
    batch = trainer_conf.get("train_batch_size", 1)

    # ---- Memory estimate ----
    est_gib = estimate_dataloader_memory_gib(conf)
    avail_gib = _available_ram_gib()

    if est_gib > 0:
        logger.info(
            "DataLoader memory estimate: %.1f GiB (workers=%d × prefetch=%d × batch=%d)",
            est_gib,
            workers,
            prefetch,
            batch,
        )
        if avail_gib > 0:
            pct = 100 * est_gib / avail_gib
            if pct > 80:
                logger.warning(
                    "DataLoader may use ~%.1f GiB (%.0f%% of %.1f GiB available RAM). "
                    "Training could hang or OOM. Consider reducing "
                    "thread_workers (currently %d) or prefetch_factor (currently %d) "
                    "in your trainer config.",
                    est_gib,
                    pct,
                    avail_gib,
                    workers,
                    prefetch,
                )
            elif pct > 50:
                logger.info(
                    "DataLoader memory (%.1f GiB) is %.0f%% of available RAM (%.1f GiB). "
                    "Looks OK, but watch memory if you increase workers or batch size.",
                    est_gib,
                    pct,
                    avail_gib,
                )

    # ---- First-batch timeout ----
    result: dict = {}
    exc: dict = {}

    def _fetch():
        try:
            result["batch"] = _fetch_one_batch(loader)
        except Exception as e:
            exc["e"] = e

    logger.info("Preflight: fetching first training batch (timeout=%.0fs) …", timeout_s)
    t0 = time.monotonic()
    thread = threading.Thread(target=_fetch, daemon=True)
    thread.start()
    thread.join(timeout=timeout_s)
    elapsed = time.monotonic() - t0

    if thread.is_alive():
        # Build a helpful diagnostic message
        mem_hint = (
            f"Estimated DataLoader RAM: {est_gib:.1f} GiB "
            f"({100 * est_gib / avail_gib:.0f}% of {avail_gib:.1f} GiB available). "
            if est_gib > 0 and avail_gib > 0
            else ""
        )
        raise RuntimeError(
            f"\n\n{'=' * 70}\n"
            f"DATA LOADING HANG DETECTED — first batch took >{timeout_s:.0f}s\n"
            f"{'=' * 70}\n"
            f"{mem_hint}\n"
            f"Common causes and fixes:\n"
            f"  1. Too many DataLoader workers using too much RAM:\n"
            f"       thread_workers: {workers}  →  try thread_workers: 1\n"
            f"  2. prefetch_factor too high:\n"
            f"       prefetch_factor: {prefetch}  →  try prefetch_factor: 1\n"
            f"  3. Data files not accessible or very slow filesystem:\n"
            f"       Check your data paths are readable from this node.\n"
            f"  4. Workers forking inside a distributed job (common on Derecho):\n"
            f"       Try setting thread_workers: 0 to use the main process only.\n"
            f"{'=' * 70}\n"
        )

    if "e" in exc:
        raise exc["e"]

    logger.info("Preflight: first batch ready in %.1fs.", elapsed)


# ---------------------------------------------------------------------------
# GPU memory check
# ---------------------------------------------------------------------------


class PreflightRestoreError(RuntimeError):
    """:func:`synthetic_step` could not put the model or optimizer back as it found them.

    Unlike a failed measurement, this is not safe to skip: training would go on from
    a partly restored state.
    """


def _cpu_copy(obj: Any) -> Any:
    """A deep copy of a (nested) state dict with every tensor cloned to the CPU."""
    import torch

    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_cpu_copy(v) for v in obj)
    return obj


def synthetic_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer, x: torch.Tensor) -> None:
    """Run one forward/backward/optimizer step on *x* and leave no trace of it.

    The step allocates what a real one does (activations, gradients, optimizer
    state), so peak memory is measured faithfully. But it runs on the real model
    and optimizer, so everything it touches is put back afterwards: the
    parameters, their ``.grad``, the module buffers (spectral norm's
    power-iteration vectors, norm statistics) and the optimizer state (Adam's
    moments, step count and learning rate). The parameters and optimizer state
    are held on the CPU meanwhile, about one extra copy of each in host memory.
    Train/eval mode is left alone: forward and backward do not change it.

    Restoring the parameters matters even though the step's update is thrown
    away: an all-zero input can make a normalization layer divide by zero, and a
    non-finite gradient turns the update into NaN weights.

    Without this, a resumed job's restored Adam moments were overwritten by the
    gradient of ``mean(model(zeros))``; with the scheduler past its warmup, the
    next real steps followed that bogus direction at full learning rate and
    training diverged right after every resume.

    Raises:
        PreflightRestoreError: if putting the state back fails. Any error from
            the step itself (out of memory, say) propagates as it is.
    """
    import torch

    params = list(model.parameters())
    saved_params = [p.detach().to("cpu", copy=True) for p in params]
    saved_grads = [p.grad for p in params]  # set aside (not copied): backward then allocates fresh ones
    saved_buffers = {name: buf.detach().clone() for name, buf in model.named_buffers()}
    saved_optimizer = _cpu_copy(optimizer.state_dict())
    for p in params:
        p.grad = None
    try:
        model(x).mean().backward()
        optimizer.step()
    finally:
        try:
            optimizer.load_state_dict(saved_optimizer)  # drops state the step created, restores the rest
            with torch.no_grad():
                for p, saved in zip(params, saved_params):
                    p.copy_(saved)
                for name, buf in model.named_buffers():
                    if name in saved_buffers:
                        buf.copy_(saved_buffers[name])
            for p, grad in zip(params, saved_grads):
                p.grad = grad
        except Exception as e:
            raise PreflightRestoreError(
                f"synthetic_step could not restore the model and optimizer after the synthetic step: {e}"
            ) from e


def check_model_gpu_memory(conf: dict, model, optimizer, rank: int = 0) -> None:
    """Run a synthetic forward/backward/optimizer step and log peak VRAM.

    Creates a zero-filled batch of the expected input shape, runs it through
    the model, backprops, and steps the optimizer (see :func:`synthetic_step`,
    which leaves the model and optimizer as it found them). Logs peak VRAM so
    users can verify their model fits on the target GPU before a long training run.

    Input channel count is inferred from the model config:
        frames × (channels × levels + surface_channels + input_only_channels)

    Models that measured their shapes from the data (``model.data_shape``, e.g.
    wxformer_simple) use those measured shapes instead.

    Skips silently if:
      - rank != 0 (only report from rank 0)
      - CUDA is not available
      - input channels cannot be inferred (returns 0)
      - the synthetic pass fails (out of memory, say); the model and optimizer
        have been restored by then

    A failure to restore the model or optimizer is not skipped: the
    :class:`PreflightRestoreError` propagates, so training does not go on from
    a partly restored state.

    Args:
        conf:      Full training config dict.
        model:     The unwrapped model. The trainer skips this check for
                   DDP/FSDP-wrapped and sharded models (see ``base_trainer.py``).
        optimizer: The optimizer (used to test a full optimizer step).
        rank:      Global rank. Check only runs on rank 0.
    """
    import torch

    if rank != 0 or not torch.cuda.is_available():
        return

    model_conf = conf.get("model", {})
    trainer_conf = conf.get("trainer", {})

    H = model_conf.get("image_height", 721)
    W = model_conf.get("image_width", 1440)
    B = trainer_conf.get("train_batch_size", 1)

    frames = model_conf.get("frames", 1)
    channels_3d = model_conf.get("channels", 0)
    levels = model_conf.get("levels", 0)
    surface_ch = model_conf.get("surface_channels", 0)
    input_only_ch = model_conf.get("input_only_channels", 0)
    C_in = frames * (channels_3d * levels + surface_ch + input_only_ch)

    # Models that measured their shapes from the data (wxformer_simple) know them
    # better than the config does.
    data_shape = getattr(getattr(model, "module", model), "data_shape", None)
    if data_shape:
        H, W = data_shape["image_height"], data_shape["image_width"]
        C_in = data_shape["input_channels"] * data_shape["frames"]

    if C_in == 0:
        logger.warning("check_model_gpu_memory: cannot infer input channels from model config; skipping GPU check.")
        return

    try:
        device = next(model.parameters()).device
        torch.cuda.reset_peak_memory_stats(device)

        synthetic_step(model, optimizer, torch.zeros(B, C_in, H, W, device=device))

        peak_mib = torch.cuda.max_memory_allocated(device) / 2**20
        total_mib = torch.cuda.get_device_properties(device).total_memory / 2**20
        logger.info(
            "GPU memory check: peak %.0f MiB / %.0f MiB (%.0f%%) for batch_size=%d, H=%d, W=%d, C_in=%d",
            peak_mib,
            total_mib,
            100 * peak_mib / total_mib,
            B,
            H,
            W,
            C_in,
        )

        torch.cuda.empty_cache()

    except PreflightRestoreError:
        raise
    except Exception as e:
        logger.warning("check_model_gpu_memory: synthetic GPU pass failed (%s); skipping.", e)

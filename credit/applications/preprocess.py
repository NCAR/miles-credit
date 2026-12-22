import argparse
import copy
import logging
import os
import shutil
import sys
import warnings
from datetime import UTC, datetime
from os.path import expandvars

import torch
import torch.distributed as dist
import yaml
from bridgescaler import save_scaler_dict
from torch.distributed import barrier, gather_object

from credit.config_paths import resolve_config_paths
from credit.datasets.gen_2.channel_utils import DEFAULT_SCHEMA_FILENAME, ChannelSchema
from credit.distributed import DISTRIBUTED_MODES, select_device, get_rank_info, setup
from credit.preblock import BridgeScalerTransform, apply_preblocks_before_scaler, build_preblocks
from credit.preblock.scaler import (
    combine_scaler_dicts,
    fit_physical_target_stats,
    move_scaler_dict_to_cpu,
    physical_stats_path,
    scaler_dict_from_stats,
)
from credit.config import ConfigError, load_config
from credit.run_config import sync_run_config
from credit.seed import seed_everything
from credit.trainers.utils import cycle, effective_mode, load_dataloader, load_dataset

logger = logging.getLogger("preprocess")


def _backup_existing_file(path: str) -> str | None:
    """Move an existing file aside with a UTC timestamp before replacement."""
    if not os.path.isfile(path):
        return None

    root, extension = os.path.splitext(path)
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    backup_path = f"{root}_{timestamp}{extension}"
    suffix = 1
    while os.path.exists(backup_path):
        backup_path = f"{root}_{timestamp}_{suffix}{extension}"
        suffix += 1

    shutil.move(path, backup_path)
    logger.warning("Existing scaler moved from %s to %s.", path, backup_path)
    return backup_path


def _scaler_probe_range(scaler):
    """Return ``(lo, hi, label)`` normalized probe endpoints for a fitted scaler.

    The endpoints span the range of normalized values the scaler typically
    produces, so an inverse transform reveals what physical values each scaler
    maps that range to:

      - minmax    -> ``[0, 1]``
      - standard  -> ``[-4, 4]`` (±4 standard deviations)
      - quantile  -> ``[0, 1]`` for a uniform output distribution, otherwise
                     ``[-4, 4]`` (e.g. normal/logistic)
    """
    cls = type(scaler).__name__
    if "MinMax" in cls:
        return 0.0, 1.0, "minmax [0, 1]"
    if "Quantile" in cls:
        distribution = getattr(scaler, "distribution", "uniform")
        if distribution == "uniform":
            return 0.0, 1.0, f"quantile-{distribution} [0, 1]"
        return -4.0, 4.0, f"quantile-{distribution} [-4, 4]"
    return -4.0, 4.0, "standard [-4, 4]"


def _scaler_device(scaler):
    """Best-effort lookup of the torch device holding a scaler's fitted stats."""
    for attr in ("mean_x_", "var_x_", "min_x_", "max_x_", "min_tensor", "max_tensor"):
        t = getattr(scaler, attr, None)
        if torch.is_tensor(t):
            return t.device
        if isinstance(t, dict):
            for v in t.values():
                if torch.is_tensor(v):
                    return v.device
    return torch.device("cpu")


def _log_single_scaler(scaler, name, logger):
    """Log the fitted parameters of one leaf scaler, one line per channel/level."""
    columns = list(getattr(scaler, "x_columns_", []) or [])
    cls = type(scaler).__name__
    lo, hi, label = _scaler_probe_range(scaler)
    logger.info("Scaler '%s' [%s] — %d channel(s), probe range %s", name, cls, len(columns), label)

    mean = getattr(scaler, "mean_x_", None)
    var = getattr(scaler, "var_x_", None)
    vmin = getattr(scaler, "min_x_", None)
    vmax = getattr(scaler, "max_x_", None)

    # Inverse-transform the normalized probe endpoints to physical units. A
    # (2, n_channels) probe tensor works for both channels-first and
    # channels-last scalers (the channel dim is dim 1 either way).
    inv = None
    if columns:
        try:
            device = _scaler_device(scaler)
            probe = torch.tensor([[lo] * len(columns), [hi] * len(columns)], dtype=torch.float32, device=device)
            with torch.no_grad():
                inv = scaler.inverse_transform(probe).detach().cpu()
        except Exception as exc:  # noqa: BLE001 - logging-only, never fail preprocessing
            logger.warning("  could not inverse-transform probe for '%s': %s", name, exc)

    for i, col in enumerate(columns):
        parts = []
        if mean is not None and var is not None:
            parts.append(f"mean={float(mean[i]):.4g} var={float(var[i]):.4g}")
        if vmin is not None and vmax is not None:
            parts.append(f"min={float(vmin[i]):.4g} max={float(vmax[i]):.4g}")
        if inv is not None:
            parts.append(f"inv[{lo:g} -> {hi:g}]=[{float(inv[0, i]):.4g}, {float(inv[1, i]):.4g}]")
        logger.info(
            "    %s: %s",
            col + 1 if isinstance(col, int) else col,
            "  ".join(parts) if parts else "(no stats available)",
        )


def log_fitted_scalers(scaler_dict, logger, path=()):
    """Recursively log every fitted scaler in a nested ``scaler[data_type][source][var]`` dict."""
    for key, value in scaler_dict.items():
        if isinstance(value, dict):
            log_fitted_scalers(value, logger, path + (key,))
        else:
            _log_single_scaler(value, "/".join(path + (key,)), logger)


def _save_physical_stats(all_physical, preblocks, scaler_block_keys):
    """Write each scaler's ``*_physical.json`` sidecar of exact physical-unit target stats.

    ``all_physical`` holds one ``{unit_block_key: {"target": {source: {var: scaler}}}}``
    dict per rank, keyed by the unit-changing preblock (``log_transform``,
    ``sqrt_transform``). The fits are combined across ranks, then each scaler file
    gets the physical statistics of the transformed target variables it scales.
    """
    fits = [p for p in all_physical if p]
    if not fits:
        return
    # var_key -> (source, scaler). The first block (in chain order) to transform a
    # variable wins: it is the one that saw the variable in physical units.
    by_var = {}
    for unit_stats in combine_scaler_dicts(fits).values():
        for source, scalers in unit_stats["target"].items():
            for var_key, scaler in scalers.items():
                by_var.setdefault(var_key, (source, scaler))
    for scaler_key in scaler_block_keys:
        scaler_block = preblocks[scaler_key]
        scaled_vars = {
            var_key for scalers in (scaler_block.scaler or {}).get("target", {}).values() for var_key in scalers
        }
        sidecar = {}
        for var_key in sorted(scaled_vars & set(by_var)):
            source, scaler = by_var[var_key]
            sidecar.setdefault(source, {})[var_key] = scaler
        if not sidecar:
            continue
        path = physical_stats_path(scaler_block.scaler_path)
        _backup_existing_file(path)
        save_scaler_dict({"target": sidecar}, path)
        logger.info(
            "Saved physical-unit statistics of transformed (log/sqrt) targets %s to %s",
            sorted(v for s in sidecar.values() for v in s),
            path,
        )


def _scaler_block_keys(preblocks) -> list[str]:
    """Names of every BridgeScalerTransform preblock, after checking each has its own scaler_path.

    A config may pair a standard-scaled group of variables with a quantile-scaled group,
    which takes two blocks (scaler_type is one value per block), so collect them all.
    Each scaler is saved to its own scaler_path (training loads each block's file
    independently); two blocks sharing a path would overwrite each other, so reject
    that here. ``credit check`` flags the same condition statically.
    """
    keys = [k for k, v in preblocks.items() if isinstance(v, BridgeScalerTransform)]
    if not keys:
        raise ValueError("BridgeScalerTransform not found in preblocks.")
    seen_paths: dict[str, str] = {}
    for scaler_key in keys:
        # Normalize aggressively so `~/x.json`, `$HOME/x.json`, and relative
        # spellings of the same file all collide.
        path = os.path.realpath(os.path.expanduser(expandvars(preblocks[scaler_key].scaler_path)))
        if path in seen_paths:
            raise ValueError(
                f"BridgeScalerTransform blocks '{seen_paths[path]}' and '{scaler_key}' both write to "
                f"scaler_path '{path}'. Each scaler preblock must use a distinct scaler_path."
            )
        seen_paths[path] = scaler_key
    return keys


def write_scalers_from_stats(conf: dict, mean_path: str, std_path: str) -> list[str]:
    """Write every scaler preblock's scaler_path from mean/std NetCDF files instead of fitting it.

    For gen1-style statistics files (one mean/std per variable, per level or per gridpoint),
    such as those shipped with a released gen1 model. No training data is read. Each block
    must be a standard scaler and must not come after a preblock that changes units (log or
    sqrt transform): the files hold statistics of the raw values. Returns the paths written.
    """
    for path in (mean_path, std_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Statistics file not found: {os.path.abspath(path)}")
    preblocks = build_preblocks(conf)
    scaler_keys = _scaler_block_keys(preblocks)
    block_confs = (conf.get("preblocks") or {}).get("per_step") or {}

    written = []
    unit_blocks = []
    for name, block in preblocks.items():
        if getattr(block, "changes_units", False):
            unit_blocks.append(name)
        if name not in scaler_keys:
            continue
        scaler_type = ((block_confs.get(name) or {}).get("args") or {}).get("scaler_type", "standard")
        if scaler_type != "standard":
            raise ValueError(
                f"Scaler block '{name}' has scaler_type '{scaler_type}'; --from-stats only builds standard scalers."
            )
        if unit_blocks:
            raise ValueError(
                f"Scaler block '{name}' comes after {unit_blocks}, which change units, but the statistics "
                "files describe the raw values. Run `credit preprocess` without --from-stats to fit it."
            )
        scaler = scaler_dict_from_stats(conf, block, mean_path, std_path)
        scaler_path = expandvars(block.scaler_path)
        os.makedirs(os.path.dirname(os.path.abspath(scaler_path)), exist_ok=True)
        _backup_existing_file(scaler_path)
        save_scaler_dict(scaler, scaler_path)
        logger.info("Wrote scaler for preblock '%s' from %s and %s to %s", name, mean_path, std_path, scaler_path)
        log_fitted_scalers(scaler, logger)
        written.append(scaler_path)
    return written


def main():
    # gcsfs/aiohttp leave their async SSL transports open until garbage collection,
    # which triggers a benign "unclosed transport" ResourceWarning from asyncio at
    # teardown (after the scalers have already been fitted and saved). Silence it.
    warnings.filterwarnings("ignore", category=ResourceWarning)
    warnings.filterwarnings("ignore", category=UserWarning, module="bridgescaler")
    # Suppress the resource_tracker subprocess's "leaked semaphore" warning.
    # warnings.filterwarnings has no effect on subprocesses; PYTHONWARNINGS is inherited
    # at subprocess startup so the filter applies before the tracker's final audit runs.
    # The warning is cosmetic: the tracker still unlinks the semaphores — the unregister
    # acknowledgment from workers just arrives after the audit due to a timing race.
    _pw = os.environ.get("PYTHONWARNINGS", "")
    _addon = "ignore::UserWarning:multiprocessing.resource_tracker"
    if _addon not in _pw:
        os.environ["PYTHONWARNINGS"] = (_pw + "," + _addon).lstrip(",")
    parser = argparse.ArgumentParser(
        epilog="""
Examples:
  # Recommended: submit via PBS using the credit CLI.
  # Note: torchrun is hardcoded internally; --device and --backend cannot be forwarded.
  # Device selection is automatic based on hardware detected at runtime (GPU if available, CPU otherwise).
  credit submit --cluster casper  -c config.yml --mode preprocess
  credit submit --cluster derecho -c config.yml --mode preprocess

  # For reference only (not the recommended path): run directly with torchrun.
  # GPU run (auto-selects nccl backend)
  torchrun --nproc_per_node=4 preprocess.py -c config.yml

  # CPU-only run (auto-selects gloo backend)
  torchrun --nproc_per_node=4 preprocess.py -c config.yml --device cpu

  # Force a specific device and backend
  torchrun --nproc_per_node=4 preprocess.py -c config.yml --device cuda:0 --backend nccl
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-c", "--config", dest="model_config", required=True, type=str, help="Path to config file")
    parser.add_argument(
        "-b",
        "--backend",
        type=str,
        default=None,
        choices=["nccl", "gloo", "mpi"],
        help="Backend for distributed communication. Defaults to 'gloo' (preprocess only needs CPU collectives).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (e.g. 'cpu', 'cuda', 'cuda:0'). Defaults to GPU if available.",
    )
    parser.add_argument(
        "--log-all-ranks",
        action="store_true",
        default=False,
        help="Emit INFO logs from all workers, not just rank 0. Useful for debugging per-worker data issues.",
    )
    parser.add_argument(
        "--from-stats",
        nargs=2,
        metavar=("MEAN_NC", "STD_NC"),
        default=None,
        help="Build each scaler from existing mean/std NetCDF files (e.g. a gen1 model's) instead of fitting "
        "it on the training data. No data is read; runs in seconds on one process.",
    )
    args = parser.parse_args()
    args.model_config = os.path.abspath(args.model_config)  # so errors report a full path
    try:
        conf = load_config(args.model_config)
    except (OSError, yaml.YAMLError, ConfigError) as exc:
        print(f"ERROR: failed to load config file '{args.model_config}': {exc}", file=sys.stderr)
        sys.exit(1)
    # Relative paths in the config resolve against its directory, not the cwd.
    resolve_config_paths(conf, args.model_config)
    local_rank, world_rank, world_size = get_rank_info(effective_mode(conf))
    rank = world_rank
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    if not root.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
        root.addHandler(ch)
    gettrace = getattr(sys, "gettrace", None)
    level = (
        (logging.DEBUG if gettrace and gettrace() else logging.INFO)
        if (rank == 0 or args.log_all_ranks)
        else logging.WARNING
    )
    for h in root.handlers:
        h.setLevel(level)
    logger.info("Loaded config file: %s", args.model_config)
    save_loc = expandvars(conf["save_loc"])
    os.makedirs(save_loc, exist_ok=True)
    if rank == 0:
        sync_run_config(args.model_config, save_loc)

    # Write the channel schema alongside the scaler. Like model.yml (synced above), it is
    # refreshed on every run so a re-run after a config change never leaves a stale layout;
    # inference reads this file to reconstruct diagnostics, which never appear
    # in target-less batches. Training re-derives and re-validates it anyway.
    if rank == 0:
        try:
            ChannelSchema.from_config(conf).save(os.path.join(save_loc, DEFAULT_SCHEMA_FILENAME))
        except (KeyError, ValueError) as e:
            root.warning(
                "Could not derive channel schema from config (%s); %s not written.", e, DEFAULT_SCHEMA_FILENAME
            )

    if args.from_stats:
        # No data and no collectives: rank 0 writes the files, any other rank has nothing to do.
        if rank == 0:
            write_scalers_from_stats(conf, *(os.path.abspath(p) for p in args.from_stats))
        return

    if args.device is not None:
        device = select_device(local_rank, device=args.device, set_benchmark=True)
    else:
        device = select_device(local_rank, set_benchmark=True)

    # Preprocess only gathers CPU scaler objects, so gloo suffices regardless of trainer mode.
    backend = args.backend or "gloo"
    if effective_mode(conf) in DISTRIBUTED_MODES:
        setup(rank, world_size, effective_mode(conf), backend)

    trainer_conf = conf["trainer"]
    # Build preblocks and validate the scaler layout *before* touching the dataset,
    # so a config error fails fast without waiting on (network-backed) data loading.
    preblocks = build_preblocks(conf)
    scaler_block_keys = _scaler_block_keys(preblocks)
    # Log- and sqrt-transformed targets are scored in physical units by BaseLoss and
    # the gen2 metrics, but their scaler only sees transformed values. Fit their exact
    # physical-unit statistics alongside, on the batch as it reaches each such block.
    unit_block_keys = [
        k for k, v in preblocks.items() if getattr(v, "changes_units", False) and "target" in v.data_types
    ]
    physical_stats = {}

    # Force forecast_len=1 so the dataloader only yields IC batches (step i=0).
    # Using forecast_len > 1 would feed the same timestamps at multiple step
    # offsets into the scaler fit, duplicating samples and skewing statistics.
    preprocess_conf = copy.deepcopy(conf)
    preprocess_conf["data"]["forecast_len"] = 1
    train_dataset = load_dataset(preprocess_conf, is_train=True)
    # persistent_workers=False: preprocess is a single pass, so workers are not needed
    # across epochs. The iterator then lives only in the cycle() frame and is collected
    # immediately when del dl runs — semaphores are unregistered well before process exit.
    train_loader = load_dataloader(
        preprocess_conf, train_dataset, rank=rank, world_size=world_size, is_train=True, persistent_workers=False
    )
    seed = conf.get("seed", 42) + rank
    seed_everything(seed)
    _bpe = trainer_conf.get("batches_per_epoch", 0) or 0
    if hasattr(train_loader.sampler, "batches_per_epoch"):
        dataset_batches = train_loader.sampler.batches_per_epoch()
    elif hasattr(train_loader.dataset, "batches_per_epoch"):
        dataset_batches = train_loader.dataset.batches_per_epoch()
    else:
        dataset_batches = len(train_loader)
    batches_per_epoch = _bpe if 0 < _bpe < dataset_batches else dataset_batches
    dl = cycle(train_loader)
    for i in range(batches_per_epoch):
        logger.info(f"Worker {rank}: Processing batch {i + 1} of {batches_per_epoch}.")
        batch = next(dl)
        # Fit each scaler on the batch as it exists just before that scaler in the
        # preblock chain. Re-applying the pre-scaler preblocks per scaler is safe
        # because preblocks never mutate the raw batch (see apply_preblocks_before_scaler).
        for scaler_key in scaler_block_keys:
            processed_batch = apply_preblocks_before_scaler(preblocks, batch, device, stop_key=scaler_key)
            preblocks[scaler_key].fit_scaler_batch(processed_batch)
        # Expanded by the scaler fits above; grid-wise variables keep that layout here.
        spatial_variables = [v for k in scaler_block_keys for v in preblocks[k].spatial_variables]
        for unit_key in unit_block_keys:
            pre_unit_batch = apply_preblocks_before_scaler(preblocks, batch, device, stop_key=unit_key)
            fitted = fit_physical_target_stats(
                preblocks[unit_key], pre_unit_batch, physical_stats.get(unit_key), spatial_variables
            )
            if fitted is not None:
                physical_stats[unit_key] = fitted
    del dl  # iterator lives only here; refcount → 0, workers shut down immediately
    del train_loader

    # In multi-GPU runs every rank must reach the gather collectives together and
    # in the same order; the ModuleDict preserves config order identically on all ranks.
    if dist.is_initialized() and world_size > 1:
        barrier()

    for scaler_key in scaler_block_keys:
        scaler_block = preblocks[scaler_key]
        # Gather the per-rank fitted scaler dicts onto rank 0 (or run single-process).
        if dist.is_initialized() and world_size > 1:
            all_scalers = [None] * world_size if rank == 0 else None
            gather_object(move_scaler_dict_to_cpu(scaler_block.scaler), all_scalers, dst=0)
        else:
            all_scalers = [scaler_block.scaler]

        if rank == 0:
            logger.info("Combining scalers for preblock '%s'.", scaler_key)
            combined_scaler = combine_scaler_dicts(all_scalers)
            scaler_path = expandvars(scaler_block.scaler_path)
            _backup_existing_file(scaler_path)
            save_scaler_dict(combined_scaler, scaler_path)
            logger.info("Saved fitted scaler for preblock '%s' to %s", scaler_key, scaler_path)
            logger.info("Fitted scaler values for preblock '%s' by variable:", scaler_key)
            log_fitted_scalers(combined_scaler, logger)

    if unit_block_keys:
        if dist.is_initialized() and world_size > 1:
            all_physical = [None] * world_size if rank == 0 else None
            gather_object(move_scaler_dict_to_cpu(physical_stats), all_physical, dst=0)
        else:
            all_physical = [physical_stats]
        if rank == 0:
            _save_physical_stats(all_physical, preblocks, scaler_block_keys)

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

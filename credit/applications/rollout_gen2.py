"""
rollout_gen2.py
---------------
Combined batch + single-forecast rollout for CREDIT Gen2 models.

Mirrors the trainer_gen2.py inner loop exactly — the same full_data_dict super-dict
flows through preblocks → model → postblocks → assemble_rollout_batch at every step.
No manual denormalization, no flat-tensor surgery (update_x / build_channel_layout).

Config key:  inference.run_mode   (batch | single)
CLI override: --run-mode, --init-time, --save-dir, --mode, --noise-scale

Optional ``inference.noise_scale`` multiplies the learned noise amplitude of every
StochasticDecompositionLayer (SDL) in an ensemble model before rollout: ``0.0``
collapses it to its deterministic mean member; absent or ``1.0`` keeps the trained
amplitude. Ignored by models without SDL layers (a warning is logged).

Usage
-----
# Batch hindcast (uses inference.batch_forecast from config):
    python rollout_gen2.py -c config/example-end-to-end.yml

# Single forecast (overrides inference.single_forecast.start_datetime):
    python rollout_gen2.py -c config/example-end-to-end.yml --init-time 2020-06-01T00

# SDL ensemble member with half the trained noise amplitude:
    python rollout_gen2.py -c config.yml --noise-scale 0.5

# Multi-GPU DDP:
    torchrun --standalone --nproc-per-node=4 -m credit.applications.rollout_gen2 -c config.yml
"""

import logging
import multiprocessing as mp
import os
import sys
import warnings
from argparse import ArgumentParser, Namespace
import pandas as pd
import torch
import torch.distributed as dist
import yaml
from torch.utils.data import DataLoader

from credit import events
from credit.config_paths import resolve_config_paths
from credit.datasets.gen_2.multi_source import MultiSourceDataset
from credit.datasets.gen_2.channel_utils import ChannelSchema
from credit.datasets.gen_2._utils import to_calendar  # pyright: ignore[reportPrivateUsage]
from credit.distributed import get_rank_info, select_device, setup
from credit.models.wxformer.stochastic_decomposition_layer import scale_sdl_noise
from credit.output_gen2 import ForecastWriter
from credit.postblock import build_postblocks
from credit.rollout_args import apply_cli_overrides, check_rollout_flags, init_time_arg
from credit.preblock import attach_channel_schema, build_preblocks
from credit.seed import seed_everything
from credit.trainers.rollout_utils import (
    apply_inference_overrides,
    batch_init_times,
    load_model_for_inference,
    parse_length,
    run_forecast,
    with_inference_datetime_bounds,
)
from credit.trainers.utils import cleanup
from credit.samplers import MultiStepBatchSamplerSubset

logger = logging.getLogger("rollout_gen2")
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _build_parser() -> ArgumentParser:
    """Build the ``rollout_gen2`` argument parser (``credit rollout`` forwards its flags here)."""
    parser = ArgumentParser(
        description="CREDIT Gen2 combined batch + single-forecast rollout.",
        epilog="""
Examples:
  # Batch hindcast (run_mode from config):
      python rollout_gen2.py -c config/example-end-to-end.yml

  # Single forecast (overrides start_datetime):
      python rollout_gen2.py -c config.yml --run-mode single --init-time 2020-06-01T00

  # Multi-GPU DDP:
      torchrun --standalone --nproc-per-node=4 -m credit.applications.rollout_gen2 -c config.yml
        """,
    )
    parser.add_argument("-c", "--config", dest="model_config", required=True, help="Path to Gen2 YAML config.")
    parser.add_argument(
        "--run-mode",
        type=str,
        default=None,
        choices=["batch", "single"],
        help="Override inference.run_mode from config.",
    )
    parser.add_argument(
        "--init-time",
        type=init_time_arg,
        default=None,
        help="Single-forecast init time in naive UTC (ISO 8601, e.g. 2020-06-01T00). "
        "Overrides inference.single_forecast.start_datetime and implies --run-mode single.",
    )
    parser.add_argument(
        "--save-dir", type=str, default=None, help="Output directory. Overrides inference.save_forecast."
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["none", "ddp", "fsdp"],
        help="Distributed backend. Overrides inference.mode (use 'none' for a single process without "
        "torchrun). Unrelated to --run-mode, which picks batch vs single forecasts.",
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=None,
        help="Scale every SDL noise_factor before rollout (0.0 = deterministic mean member). "
        "Overrides inference.noise_scale.",
    )
    parser.add_argument(
        "-p", "--procs", dest="num_cpus", type=int, default=4, help="CPU workers for async output pool."
    )
    parser.add_argument(
        "--log-all-ranks",
        action="store_true",
        default=False,
        help="Emit INFO logs from all workers, not just rank 0. Useful for debugging per-worker issues.",
    )
    return parser


def _parse_args(argv: list[str] | None = None) -> Namespace:
    """Parse and cross-validate rollout arguments (``argv=None`` reads ``sys.argv``)."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        check_rollout_flags(args.run_mode, args.init_time)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main() -> None:
    args = _parse_args()
    args.model_config = os.path.abspath(args.model_config)  # so errors report a full path

    # ── Load config ──────────────────────────────────────────────────────────
    try:
        with open(args.model_config) as f:
            conf = yaml.load(f, Loader=yaml.FullLoader)
    except Exception as exc:
        print(f"ERROR: failed to load config file '{args.model_config}': {exc}", file=sys.stderr)
        sys.exit(1)

    assert "source" in conf["data"], (
        "rollout_gen2.py requires the Gen2 nested data schema (conf['data']['source']). "
        "For Gen1 configs use the legacy rollout scripts."
    )
    assert "inference" in conf, "Config is missing an 'inference:' section. Use example-end-to-end.yml as a template."

    # Relative paths in the config resolve against its directory, not the cwd.
    # Done before the CLI overrides, so --save-dir stays relative to the cwd like any other CLI path.
    resolve_config_paths(conf, args.model_config)
    conf["save_loc"] = os.path.expandvars(conf["save_loc"])

    # ── CLI overrides ─────────────────────────────────────────────────────────
    inf_conf = apply_cli_overrides(conf["inference"], args)

    run_mode = inf_conf.get("run_mode", "batch")
    assert run_mode in ("batch", "single"), f"inference.run_mode must be 'batch' or 'single', got {run_mode!r}"

    save_dir = os.path.expanduser(os.path.expandvars(inf_conf["save_forecast"]))
    os.makedirs(save_dir, exist_ok=True)

    # ── Inference-scoped data/preblocks/postblocks overrides ────────────────────
    # Optional: inference.data / inference.preblocks / inference.postblocks each
    # independently replace the corresponding top-level block for this rollout,
    # falling back to the top-level (training) block when absent. Must run before
    # anything below reads conf["data"]/preblocks/postblocks.
    schema_conf = apply_inference_overrides(conf)

    # ── Init times ───────────────────────────────────────────────────────────
    timestep = conf["data"]["timestep"]
    # CF calendar for the init schedule. Config-declared here; if the config is
    # silent and the data is non-standard, MultiSourceDataset finds it below and
    # converts these init times into the master calendar (invalid labels such as
    # a Feb 29 init against noleap data raise at dataset construction).
    calendar = conf["data"].get("calendar", "standard")
    if run_mode == "batch":
        assert "batch_forecast" in inf_conf, "inference.batch_forecast is required for run_mode=batch."
        all_init_times = batch_init_times(inf_conf["batch_forecast"], calendar=calendar)
        n_steps = parse_length(inf_conf["batch_forecast"]["forecast_length"], timestep)
    else:
        sf = inf_conf.get("single_forecast", {})
        assert "start_datetime" in sf, (
            "inference.single_forecast.start_datetime is required for run_mode=single (or pass --init-time on the CLI)."
        )
        all_init_times = [to_calendar(pd.Timestamp(sf["start_datetime"]), calendar)]
        n_steps = parse_length(
            sf.get("forecast_length", inf_conf.get("batch_forecast", {}).get("forecast_length", "10d")), timestep
        )

    # ── Distributed setup ────────────────────────────────────────────────────
    seed_everything(conf["seed"])
    mode = inf_conf.get("mode", "none")
    local_rank, world_rank, world_size = get_rank_info(mode)
    rank = world_rank  # conventional DDP shorthand; local_rank is only needed for device assignment above

    # ── Logging ──────────────────────────────────────────────────────────────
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

    # Structured run events for credit status / the MCP (no-op outside a `credit submit` job).
    events.init(conf, rank=rank, world_size=world_size)

    device = select_device(local_rank)

    if mode in ("ddp", "fsdp"):
        setup(world_rank, world_size, mode, device_id=device if torch.cuda.is_available() else None)

    # ── Preblocks / postblocks ───────────────────────────────────────────────
    ic_preblocks = build_preblocks(conf, phase="ic_only")
    step_preblocks = build_preblocks(conf, phase="per_step")

    # Channel schema: inference batches carry no target (and diagnostics exist
    # only in targets), so without a schema the reconstruction map would cover
    # prognostics only and every diagnostic would be silently dropped from the
    # output. Prefer the schema saved at training time in save_loc.
    channel_schema = ChannelSchema.load_or_from_config(schema_conf)
    attach_channel_schema(ic_preblocks, channel_schema)
    attach_channel_schema(step_preblocks, channel_schema)

    step_postblocks = build_postblocks(conf, phase="per_step")
    rollout_postblocks = build_postblocks(conf, phase="post_rollout")

    # ── Model ────────────────────────────────────────────────────────────────
    model = load_model_for_inference(conf, device)
    model.eval()
    scale_sdl_noise(model, inf_conf.get("noise_scale"))

    # ── Dataset + DataLoader ─────────────────────────────────────────────────
    # Inject desired init times into dataset_conf so _build_master_clock uses
    # exactly these timestamps (short-circuits the full date-range scan).
    # "datetimes" is an internal key — it never appears in the user's YAML.
    # The sampler distributes init times across ranks and sequences steps so
    # that for each init time the loader yields: IC batch (step=0), then
    # (n_steps-1) dynamic-forcing-only batches (step>0).
    dataset_conf = {
        **with_inference_datetime_bounds(conf["data"], all_init_times, n_steps, timestep),
        "forecast_len": n_steps,
        "datetimes": all_init_times,
        # Forwarded into each sub-dataset's own config so dataset classes can
        # best-effort persist their native grid to {save_loc}/{source}_grid_schema.nc
        # the moment it's known — see credit.datasets.gen_2.grid_utils.
        "save_loc": conf.get("save_loc"),
    }
    from credit.registry import load_custom_objects  # imported here to avoid a module-level credit.registry import

    load_custom_objects(conf)  # register any custom classes listed under custom_objects in the config
    dataset = MultiSourceDataset(dataset_conf, return_target=False)
    # Adopt the master-clock calendar the dataset resolved (it may have been
    # found in the data files rather than declared in config); run_forecast
    # needs it to decode the batch-metadata datetimes.
    calendar = getattr(dataset, "calendar", calendar)

    # Plain (non-distributed) subset sampler: each rank takes every world_size-th
    # init time starting at its own rank, so no DistributedSampler-style padding
    # (which would repeat init times from the start of the list to make the
    # count divisible by world_size) ever happens.
    rank_indices = list(range(world_rank, len(all_init_times), world_size))
    sampler = MultiStepBatchSamplerSubset(
        dataset=dataset,
        batch_size=1,
        index_subset=rank_indices,
        num_forecast_steps=n_steps,  # IC + (n_steps-1) forcing batches = n_steps total
    )

    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=0, pin_memory=False)

    logger.info(
        "Rank %d/%d: %d init time(s), %d steps each",
        world_rank,
        world_size,
        len(rank_indices),
        n_steps,
    )

    verbose = rank == 0 or args.log_all_ranks  # gates tqdm bars and save-path notifications

    # ── Output writer ─────────────────────────────────────────────────────────
    # grid_schema resolution (real lat/lon, rectilinear vs curvilinear) is deferred
    # to the writer's first forecast step, not done here — some sources (HRRR,
    # remote ERA5) only know their native grid after the first real read, and this
    # loader runs with num_workers=0 so that read happens in this process either way.
    writer = ForecastWriter(
        output_conf=inf_conf.get("output", {}),
        conf=conf,
        n_steps=n_steps,
        dataset=dataset,
        ic_preblocks=ic_preblocks,
        step_preblocks=step_preblocks,
        verbose=verbose,
    )

    # Rank 0 reports progress for all ranks (an estimate with DDP: each rank writes about one
    # forecast for each of rank 0's); the last report comes once every rank is done.
    save_loc = os.path.expandvars(conf["save_loc"])  # as load_model_for_inference resolves it
    checkpoint = os.path.join(save_loc, "model_checkpoint.pt")
    if not os.path.isfile(checkpoint):
        checkpoint = os.path.join(save_loc, "checkpoint.pt")
    n_inits = len(all_init_times)
    progress = {
        "steps_per_init": n_steps,
        "init_range": (all_init_times[0], all_init_times[-1]) if all_init_times else None,
        "checkpoint": checkpoint,
    }
    events.sink().rollout_progress(0, n_inits, None, **progress)

    # ── Rollout ──────────────────────────────────────────────────────────────
    # batch_iter is shared across all forecasts. The sampler groups batches so
    # that each forecast consumes exactly n_steps consecutive batches (1 IC +
    # n_steps-1 forcing), in init-time order.
    # spawn (not the platform-default fork) since this process is multi-threaded by the
    # time the pool starts (NCCL/CUDA background threads), and forking a multi-threaded
    # process risks deadlocks in the child.
    with mp.get_context("spawn").Pool(args.num_cpus) as pool:
        batch_iter = iter(loader)

        for i in range(len(rank_indices)):
            run_forecast(
                conf=conf,
                n_steps=n_steps,
                save_dir=save_dir,
                ic_preblocks=ic_preblocks,
                step_preblocks=step_preblocks,
                step_postblocks=step_postblocks,
                rollout_postblocks=rollout_postblocks,
                model=model,
                batch_iter=batch_iter,
                device=device,
                pool=pool,
                save_output_fn=writer,
                verbose=verbose,
                calendar=calendar,
            )
            done = i + 1 if world_size == 1 else min(n_inits - 1, (i + 1) * world_size)
            events.sink().rollout_progress(done, n_inits, all_init_times[rank_indices[i]], **progress)

        pool.close()
        pool.join()

    # Ranks now cover unequal-size init-time subsets, so they can exit their loop
    # at different times. Wait for the slowest rank here, before any rank tears
    # down the process group — otherwise a fast rank calling cleanup() could pull
    # it out from under a still-running rank mid-collective.
    if mode in ("ddp", "fsdp"):
        dist.barrier()
        events.sink().rollout_progress(n_inits, n_inits, all_init_times[-1] if all_init_times else None, **progress)
        cleanup()


if __name__ == "__main__":
    main()

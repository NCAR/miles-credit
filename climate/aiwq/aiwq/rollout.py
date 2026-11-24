"""Batched AIWQ ensemble rollout: members on the batch dimension, model loaded once per process.

For one initialization, each process (one per GPU) takes a contiguous slice of the ensemble members
(``aiwq.perturb.member_table``; ``RANK``/``WORLD_SIZE`` from torchrun, or ``--array-index``/``--array-size`` for
a PBS job array) and runs them ``--batch-size`` at a time through the stock gen2 pipeline:

* the IC batch stacks each member's GEFS parent IC (``gefs_cam_{gefs}.nc`` in ``--ic-dir``, read through a gen2
  ``MultiSourceDataset`` exactly as ``rollout_gen2.py`` does) after adding the member's RP perturbation in
  physical units (``aiwq.perturb``); the forcing file (``--forcing``) is read once and repeated per member;
* ``credit.trainers.rollout_utils.run_forecast`` runs the stock preblocks, model and postblocks;
* ``aiwq.outputs.EnsembleAccumulator`` keeps 6-hourly and daily-mean fields on the device, and each batch is
  appended to ``{out-dir}/{YYYYmmdd_HH}/{tag}/part_{rank:03d}.zarr``.

TF32 is on by default (production; it speeds up Ampere and newer GPUs and does nothing on V100s). Gates and
verification runs pass ``--tf32 off`` (strict FP32, comparable with ``aiwq.stock``). ``--save-ics DIR`` writes
each member's realized IC (for checking against single-member stock runs).

    torchrun --nproc-per-node 4 -m aiwq.rollout -c climate/aiwq/configs/aiwq_ep69.yml --init 2026-10-22 \\
        --ic-dir .../ics/gefs.20261022/00 --forcing .../forcing/cam_forcing_20261022.nc --out-dir .../ensembles \\
        --tag ep69 --batch-size 16 --qtot-range .../training_range_qtot.nc
"""

import argparse
import copy
import itertools
import logging
import os
import subprocess
import time
from os.path import join

import numpy as np
import pandas as pd
import torch
import xarray as xr
import yaml
from torch.utils.data import default_collate

from aiwq.outputs import EnsembleAccumulator
from aiwq.perturb import load_rp, member_table, perturb_state, rp_path

logger = logging.getLogger("aiwq.rollout")
SOURCE = "CESM"
PROGNOSTIC = {"U": "3d", "V": "3d", "T": "3d", "Qtot": "3d", "PS": "2d", "TREFHT": "2d"}


def parse_members(spec, available):
    """``all``, or a comma list of numbers and ranges (``1-11,23``), restricted to ``available``."""
    if spec == "all":
        return sorted(available)
    chosen = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        chosen.extend(range(int(lo), int(hi or lo) + 1))
    missing = sorted(set(chosen) - set(available))
    if missing:
        raise ValueError(f"unknown members {missing}")
    return chosen


def shard(members, rank, world_size):
    """Contiguous slice of ``members`` for ``rank``."""
    return [int(m) for m in np.array_split(np.asarray(members), world_size)[rank]]


def rank_info(args):
    if "RANK" in os.environ:
        return int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ.get("LOCAL_RANK", 0))
    if args.array_size:
        return (
            int(args.array_index if args.array_index is not None else os.environ["PBS_ARRAY_INDEX"]),
            args.array_size,
            0,
        )
    return 0, 1, 0


def with_paths(conf, ic_path, forcing_path):
    """Copy of ``conf`` reading the prognostic IC from ``ic_path`` and forcing from ``forcing_path``."""
    conf = copy.deepcopy(conf)
    variables = conf["data"]["source"][SOURCE]["variables"]
    variables["prognostic"]["path"] = str(ic_path)
    variables["dynamic_forcing"]["path"] = str(forcing_path)
    return conf


def make_dataset(conf, init, n_steps):
    from credit.datasets.gen_2.multi_source import MultiSourceDataset
    from credit.trainers.rollout_utils import with_inference_datetime_bounds

    timestep = conf["data"]["timestep"]
    data_conf = {
        **with_inference_datetime_bounds(conf["data"], [init], n_steps, timestep),
        "forecast_len": n_steps,
        "datetimes": [init],
    }
    return MultiSourceDataset(data_conf, return_target=False)


def forcing_keys(init, n_steps, timestep):
    """Dataset keys of the forcing-only batches, as the stock sampler builds them: (init + step * dt, step).

    The timestamp selects the forcing; the step index only tells the dataset to skip the IC fields.
    """
    dt = pd.Timedelta(timestep)
    return [(pd.Timestamp(init) + step * dt, step) for step in range(1, n_steps)]


class StepTimer:
    """Wall time per named phase, synchronising the device so GPU work is attributed to the right phase."""

    def __init__(self, device):
        self.device, self.totals, self._start = device, {}, {}

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def pre(self, name):
        self._sync()
        self._start[name] = time.perf_counter()

    def post(self, name):
        self._sync()
        self.totals[name] = self.totals.get(name, 0.0) + time.perf_counter() - self._start.pop(name)

    def hook(self, module, name):
        module.register_forward_pre_hook(lambda *_: self.pre(name))
        module.register_forward_hook(lambda *_: self.post(name))

    def report(self, n_steps):
        return ", ".join(f"{k} {v / n_steps:.3f}" for k, v in sorted(self.totals.items(), key=lambda kv: -kv[1]))


def perturbed_sample(sample, rp, weight, qtot_max):
    """Copy of an IC sample with ``weight`` x ``rp`` added to its prognostic fields (physical units)."""
    if weight == 0:
        return sample
    fields = sample["input"][SOURCE]
    state = {name: fields[f"{SOURCE}/prognostic/{dim}/{name}"][:, 0].numpy() for name, dim in PROGNOSTIC.items()}
    state = {k: (v[0] if PROGNOSTIC[k] == "2d" else v) for k, v in state.items()}  # 2d: (1, H, W) -> (H, W)
    new = perturb_state(state, rp, weight, qtot_max)
    out = {"input": {SOURCE: dict(fields)}, "metadata": sample["metadata"]}
    for name, dim in PROGNOSTIC.items():
        arr = new[name][None] if dim == "2d" else new[name]
        out["input"][SOURCE][f"{SOURCE}/prognostic/{dim}/{name}"] = torch.from_numpy(
            np.ascontiguousarray(arr, np.float32)
        ).unsqueeze(1)
    return out


def save_ic(sample, parent_path, path):
    """Write a (perturbed) IC sample in the layout of the parent IC file."""
    fields = sample["input"][SOURCE]
    with xr.open_dataset(parent_path) as parent:
        ds = parent[list(PROGNOSTIC)].load()
    for name, dim in PROGNOSTIC.items():
        value = fields[f"{SOURCE}/prognostic/{dim}/{name}"][:, 0].numpy()
        ds[name].values = value[None] if dim == "3d" else value
    ds.to_netcdf(path)


def git_commit():
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.check_output(["git", "-C", here, "rev-parse", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--init", required=True)
    parser.add_argument("--ic-dir", required=True, help="directory with gefs_cam_{gefs}.nc (aiwq.ics)")
    parser.add_argument("--forcing", required=True, help="forcing file for the init (aiwq.forcing)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tag", required=True, help="output sub-directory, e.g. ep69")
    parser.add_argument("--qtot-range", required=True, help="aiwq.training_ranges output (Qtot clip after perturbing)")
    parser.add_argument("--members", default="all", help="'all' or e.g. 1-11,23")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--forecast-length", default="32d")
    parser.add_argument(
        "--tf32", choices=["off", "on"], default="on", help="TF32 matmul/conv (no effect on V100); off for verification"
    )
    parser.add_argument("--array-index", type=int)
    parser.add_argument("--array-size", type=int)
    parser.add_argument("--save-ics", help="directory for each member's realized IC")
    parser.add_argument("--rp-root", default=None, help="override the RP file root")
    parser.add_argument("--device", default=None, help="override the device (default cuda:LOCAL_RANK, else cpu)")
    parser.add_argument("--profile", action="store_true", help="time model, pre/postblocks and output per step")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    from credit.datasets.gen_2.channel_utils import ChannelSchema
    from credit.postblock import build_postblocks
    from credit.preblock import attach_channel_schema, build_preblocks
    from credit.registry import load_custom_objects
    from credit.trainers.rollout_utils import (
        apply_inference_overrides,
        load_model_for_inference,
        parse_length,
        run_forecast,
    )

    rank, world_size, local_rank = rank_info(args)
    device = torch.device(args.device or (f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = args.tf32 == "on"
    init = pd.Timestamp(args.init)

    with open(args.config) as f:
        conf = yaml.safe_load(f)
    conf = with_paths(conf, join(args.ic_dir, "gefs_cam_c00.nc"), args.forcing)
    conf.setdefault("inference", {})["mode"] = "none"
    n_steps = parse_length(args.forecast_length, conf["data"]["timestep"])
    load_custom_objects(conf)
    schema_conf = apply_inference_overrides(conf)
    ic_preblocks = build_preblocks(conf, phase="ic_only")
    step_preblocks = build_preblocks(conf, phase="per_step")
    schema = ChannelSchema.load_or_from_config(schema_conf)
    attach_channel_schema(ic_preblocks, schema)
    attach_channel_schema(step_preblocks, schema)
    step_postblocks = build_postblocks(conf, phase="per_step")
    rollout_postblocks = build_postblocks(conf, phase="post_rollout")
    model = load_model_for_inference(conf, device)
    model.eval()
    timer = StepTimer(device) if args.profile else None
    if timer:
        timer.hook(model, "model")
        for name, block in step_preblocks.items():
            timer.hook(block, f"pre:{name}")
        for name, block in step_postblocks.items():
            timer.hook(block, f"post:{name}")

    table = member_table(init)
    members = shard(parse_members(args.members, table.index), rank, world_size)
    with xr.open_dataset(args.qtot_range) as rng:
        qtot_max = rng["Qtot_max"].values
    physics = conf["postblocks"]["per_step"]["mass_fixer"]["args"]["save_loc_physics"]
    with xr.open_dataset(physics) as st:
        phis = torch.tensor(st["PHIS"].values, dtype=torch.float32)
        a_half = torch.tensor(st["hyai"].values, dtype=torch.float32)
        b_half = torch.tensor(st["hybi"].values, dtype=torch.float32)
        lat, lon = st["latitude"].values, st["longitude"].values

    datasets, ic_cache = {}, {}

    def parent_sample(gefs):
        if gefs not in ic_cache:
            ds = make_dataset(with_paths(conf, join(args.ic_dir, f"gefs_cam_{gefs}.nc"), args.forcing), init, n_steps)
            datasets[gefs] = ds
            ic_cache[gefs] = ds[(init, 0)]
        return ic_cache[gefs]

    first = table.loc[members[0], "gefs"] if members else "c00"
    parent_sample(first)
    forcing = [datasets[first][key] for key in forcing_keys(init, n_steps, conf["data"]["timestep"])]

    out_path = join(args.out_dir, init.strftime("%Y%m%d_%H"), args.tag, f"part_{rank:03d}.zarr")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if args.save_ics:
        os.makedirs(args.save_ics, exist_ok=True)
    attrs = {
        "init": str(init),
        "config": os.path.abspath(args.config),
        "checkpoint": os.path.realpath(join(os.path.expandvars(conf["save_loc"]), "checkpoint.pt")),
        "git_commit": git_commit(),
        "tf32": args.tf32,
        "forcing": os.path.abspath(args.forcing),
        "ic_dir": os.path.abspath(args.ic_dir),
    }
    logger.info(
        "rank %d/%d on %s: %d members %s..%s, batch %d, %d steps",
        rank,
        world_size,
        device,
        len(members),
        members[0] if members else "-",
        members[-1] if members else "-",
        args.batch_size,
        n_steps,
    )

    for b0 in range(0, len(members), args.batch_size):
        batch_members = members[b0 : b0 + args.batch_size]
        t0 = time.time()
        samples = []
        for m in batch_members:
            row = table.loc[m]
            rp = (
                load_rp(rp_path(init, row["rp_file"], **({"root": args.rp_root} if args.rp_root else {})))
                if row["weight"]
                else None
            )
            sample = perturbed_sample(parent_sample(row["gefs"]), rp, row["weight"], qtot_max)
            samples.append(sample)
            if args.save_ics:
                save_ic(
                    sample, join(args.ic_dir, f"gefs_cam_{row['gefs']}.nc"), join(args.save_ics, f"member_{m:03d}.nc")
                )
        n = len(samples)
        batch_iter = itertools.chain([default_collate(samples)], (default_collate([f] * n) for f in forcing))
        acc = EnsembleAccumulator(n_steps, phis, a_half, b_half)
        save_fn = acc
        if timer:
            timer.totals = {}

            def save_fn(*a, _acc=acc, **k):
                timer.pre("output")
                _acc(*a, **k)
                timer.post("output")

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        t_load = time.time()
        run_forecast(
            conf=conf,
            n_steps=n_steps,
            save_dir=None,
            ic_preblocks=ic_preblocks,
            step_preblocks=step_preblocks,
            step_postblocks=step_postblocks,
            rollout_postblocks=rollout_postblocks,
            model=model,
            batch_iter=batch_iter,
            device=device,
            pool=None,
            save_output_fn=save_fn,
            verbose=rank == 0,
            calendar="standard",
        )
        t_run = time.time()
        info = table.loc[batch_members]
        ds = acc.to_dataset(
            batch_members,
            lat,
            lon,
            member_info={
                "gefs": info["gefs"].values.astype(str),
                "copy": info["copy"].values,
                "rp_file": info["rp_file"].values,
                "rp_weight": info["weight"].values,
            },
            attrs=attrs,
        )
        encoding = {v: {"chunks": (1,) + ds[v].shape[1:]} for v in ds.data_vars if ds[v].ndim == 4}
        if b0 == 0:
            ds.to_zarr(out_path, mode="w", encoding=encoding)
        else:
            ds.to_zarr(out_path, append_dim="member")
        peak = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else float("nan")
        if timer:
            logger.info("members %s profile, s/step: %s", batch_members, timer.report(n_steps))
        logger.info(
            "members %s: load %.1fs, rollout %.1fs (%.3f s/step, %.3f s/member-step), write %.1fs, peak GPU %.1f GiB",
            batch_members,
            t_load - t0,
            t_run - t_load,
            (t_run - t_load) / n_steps,
            (t_run - t_load) / (n_steps * n),
            time.time() - t_run,
            peak,
        )
    logger.info("rank %d done: %s", rank, out_path)


if __name__ == "__main__":
    main()

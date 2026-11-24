"""Stock gen2 rollout (``credit.applications.rollout_gen2``) of one IC file, the single-member reference for gates.

Writes a copy of the config with the IC, forcing, init, length and output directory filled in, turns TF32 off
(as ``aiwq.rollout`` does by default) and runs ``rollout_gen2`` on it.

    python -m aiwq.stock -c climate/aiwq/configs/aiwq_ep69.yml --ic member_002.nc --forcing ... \\
        --init 2026-10-22 --forecast-length 2d --save-dir .../stock/member_002
"""

import argparse
import os
import runpy
import sys

import pandas as pd
import torch
import yaml

from aiwq.rollout import with_paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-c", "--config", required=True)
    parser.add_argument("--ic", required=True)
    parser.add_argument("--forcing", required=True)
    parser.add_argument("--init", required=True)
    parser.add_argument("--forecast-length", default="2d")
    parser.add_argument("--save-dir", required=True)
    args = parser.parse_args(argv)
    with open(args.config) as f:
        conf = with_paths(yaml.safe_load(f), args.ic, args.forcing)
    inference = conf.setdefault("inference", {})
    inference.update(run_mode="single", mode="none", save_forecast=os.path.abspath(args.save_dir))
    inference["single_forecast"] = {
        "start_datetime": pd.Timestamp(args.init).strftime("%Y-%m-%dT%H:%MZ"),
        "forecast_length": args.forecast_length,
    }
    os.makedirs(args.save_dir, exist_ok=True)
    config_path = os.path.join(args.save_dir, "config.yml")
    with open(config_path, "w") as f:
        yaml.safe_dump(conf, f, sort_keys=False)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    sys.argv = ["rollout_gen2.py", "-c", config_path, "-p", "1"]
    runpy.run_module("credit.applications.rollout_gen2", run_name="__main__")


if __name__ == "__main__":
    main()

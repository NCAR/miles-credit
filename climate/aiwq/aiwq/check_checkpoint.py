"""Load a checkpoint strictly into the gen2 model a config describes.

gen2 inference loads weights with ``strict=False`` (``BaseModel.load_model``), so a renamed or missing layer only
logs a warning. Run this gate once per checkpoint/config pair before any rollout::

    python -m aiwq.check_checkpoint -c climate/aiwq/configs/aiwq_ep69.yml --checkpoint .../checkpoint.pt00069.pt
"""

import argparse
import json

import torch
import yaml
from torch import nn


def strict_load(model: nn.Module, state_dict: dict) -> dict:
    """Load ``state_dict`` into ``model`` with exact key and shape matching.

    Args:
        model: the model built from the config.
        state_dict: the checkpoint's ``model_state_dict``.

    Returns:
        dict with the number of tensors and parameter values loaded.

    Raises:
        RuntimeError: on any missing or unexpected key or any shape mismatch, listing them.
    """
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(expected))
    shapes = sorted(
        f"{k}: model {tuple(expected[k].shape)} vs checkpoint {tuple(state_dict[k].shape)}"
        for k in set(expected) & set(state_dict)
        if expected[k].shape != state_dict[k].shape
    )
    if missing or unexpected or shapes:
        raise RuntimeError(
            f"Checkpoint does not match the model: {len(missing)} missing {missing[:10]}, "
            f"{len(unexpected)} unexpected {unexpected[:10]}, {len(shapes)} shape mismatches {shapes[:10]}"
        )
    model.load_state_dict(state_dict, strict=True)
    return {"tensors": len(state_dict), "values": int(sum(v.numel() for v in state_dict.values()))}


def check_checkpoint(conf: dict, checkpoint_path: str) -> dict:
    """Build the model from ``conf`` (no weights) and load ``checkpoint_path`` into it strictly.

    Args:
        conf: parsed config with a ``model`` block (and ``custom_objects`` if the model type needs them).
        checkpoint_path: a CREDIT checkpoint (a dict with ``model_state_dict``) or a bare state dict.

    Returns:
        dict with the checkpoint epoch (if stored), tensor and value counts, and the model type.
    """
    from credit.models import load_model

    model = load_model(conf, load_weights=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    result = strict_load(model, state_dict)
    result["epoch"] = checkpoint.get("epoch") if "model_state_dict" in checkpoint else None
    result["model_type"] = conf["model"]["type"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-c", "--config", required=True, help="config with the model block")
    parser.add_argument("--checkpoint", required=True, help="checkpoint file")
    args = parser.parse_args(argv)
    with open(args.config) as f:
        conf = yaml.safe_load(f)
    result = check_checkpoint(conf, args.checkpoint)
    print(json.dumps({"config": args.config, "checkpoint": args.checkpoint, **result}))


if __name__ == "__main__":
    main()

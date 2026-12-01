"""distributed_model_wrapper_gen2 on one process without a process group (single-GPU / CPU runs)."""

import logging

import torch
import torch.distributed as dist
from torch import nn

from credit.distributed import distributed_model_wrapper_gen2


def test_fsdp2_single_process_skips_without_process_group(tmp_path, caplog):
    """data: fsdp2 with world size 1 (train_gen2.py never calls init_process_group) logs and skips FSDP2.

    The warning used to call dist.get_world_size(), which raises when no default process group exists.
    """
    assert not dist.is_initialized()
    conf = {
        "save_loc": str(tmp_path),
        "trainer": {"parallelism": {"data": "fsdp2", "tensor": 1, "domain": 1}},
    }
    model = nn.Linear(4, 3)
    with caplog.at_level(logging.WARNING):
        wrapped = distributed_model_wrapper_gen2(conf, model, torch.device("cpu"))
    assert "Skipping FSDP2" in caplog.text and "world=1" in caplog.text
    out = wrapped(torch.ones(2, 4))
    assert out.shape == (2, 3)

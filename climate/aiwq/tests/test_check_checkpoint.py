"""strict_load must refuse any key or shape mismatch that gen2's strict=False loading would let through."""

import pytest
import torch
from torch import nn

from aiwq.check_checkpoint import strict_load


def _model():
    return nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2))


def test_matching_checkpoint_loads_and_copies_the_weights():
    source, target = _model(), _model()
    result = strict_load(target, source.state_dict())
    assert result == {"tensors": 4, "values": 3 * 4 + 4 + 4 * 2 + 2}
    assert torch.equal(target[0].weight, source[0].weight)


def test_missing_unexpected_and_reshaped_tensors_are_errors():
    state = _model().state_dict()
    with pytest.raises(RuntimeError, match="1 missing"):
        strict_load(_model(), {k: v for k, v in state.items() if k != "1.bias"})
    with pytest.raises(RuntimeError, match="1 unexpected"):
        strict_load(_model(), {**state, "extra.weight": torch.zeros(1)})
    with pytest.raises(RuntimeError, match="1 shape mismatches"):
        strict_load(_model(), {**state, "1.bias": torch.zeros(3)})

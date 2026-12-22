"""Regional torch.compile (credit/parallel/regional_compile.py): config parsing, region selection around activation
checkpointing, in-place compile with unchanged state-dict keys, and eager-equal values and gradients (CPU, aot_eager)."""

import pytest
import torch
import torch.nn as nn

from credit.parallel.fsdp2 import _apply_activation_checkpointing
from credit.parallel.regional_compile import (
    DEFAULTS,
    apply_regional_compile,
    parse_compile_conf,
    regional_compile_enabled,
    select_regions,
)


class Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(8, 8)

    def forward(self, x):
        return torch.nn.functional.gelu(self.lin(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self._fsdp2_shard = True
        self.inner = Inner()
        self.out = nn.Linear(8, 8)

    def forward(self, x):
        return x + self.out(self.inner(x))


class Embed(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 8)

    def forward(self, x):
        return self.proj(x)


class Net(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.embed = Embed()
        self.blocks = nn.ModuleList([Block(), Block()])
        self.head = nn.Linear(8, 2)

    def forward(self, x):
        h = self.embed(x)
        for b in self.blocks:
            h = b(h)
        return self.head(h)


def test_parse_compile_conf():
    assert parse_compile_conf(False) is None and parse_compile_conf(None) is None
    assert parse_compile_conf(True) == "whole"
    assert parse_compile_conf({}) == DEFAULTS
    assert parse_compile_conf({"enabled": False}) is None
    assert parse_compile_conf({"regions": ["Embed"], "fullgraph": True})["regions"] == ["Embed"]
    with pytest.raises(ValueError, match="dynamic=False"):
        parse_compile_conf({"dynamic": True})
    with pytest.raises(ValueError, match="unknown keys"):
        parse_compile_conf({"modes": "x"})
    with pytest.raises(TypeError):
        parse_compile_conf("yes")
    assert regional_compile_enabled({"trainer": {"compile": {}}})
    assert not regional_compile_enabled({"trainer": {"compile": True}})


def test_select_regions_shard_units_inside_checkpoint_wrappers_and_classes():
    net = Net()
    _apply_activation_checkpointing(net)
    paths = [p for p, _ in select_regions(net, {**DEFAULTS, "regions": ["Embed", "Inner"]})]
    # the blocks' inner modules (not the wrappers); Inner sits inside a selected block, so it is not selected again
    assert paths == ["embed", "blocks.0._checkpoint_wrapped_module", "blocks.1._checkpoint_wrapped_module"]
    assert [p for p, _ in select_regions(net, {**DEFAULTS, "shard_units": False, "regions": ["Inner"]})] == [
        "blocks.0._checkpoint_wrapped_module.inner",
        "blocks.1._checkpoint_wrapped_module.inner",
    ]


@pytest.mark.parametrize("ac", [False, True])
def test_compiled_in_place_keys_unchanged_and_matches_eager(ac):
    torch._dynamo.reset()
    ref, net = Net(), Net()
    if ac:
        _apply_activation_checkpointing(ref)
        _apply_activation_checkpointing(net)
    keys = list(net.state_dict())
    paths = apply_regional_compile(net, {**DEFAULTS, "regions": ["Embed"], "fullgraph": True, "backend": "aot_eager"})
    assert len(paths) == 3
    assert list(net.state_dict()) == keys  # no _orig_mod. prefix
    g = torch.Generator().manual_seed(1)
    for _ in range(2):
        x = torch.randn(3, 4, generator=g)
        y_ref, y = ref(x), net(x)
        assert torch.equal(y_ref, y)
        y_ref.square().sum().backward()
        y.square().sum().backward()
        for (n, a), b in zip(ref.named_parameters(), net.parameters()):
            assert torch.equal(a.grad, b.grad), n
        ref.zero_grad(), net.zero_grad()


def test_fullgraph_raises_on_a_graph_break():
    torch._dynamo.reset()

    class Breaks(nn.Module):
        def __init__(self):
            super().__init__()
            self._fsdp2_shard = True
            self.lin = nn.Linear(4, 4)

        def forward(self, x):
            y = self.lin(x)
            torch._dynamo.graph_break()
            return y * 2

    m = nn.Sequential(Breaks())
    apply_regional_compile(m, {**DEFAULTS, "fullgraph": True, "backend": "aot_eager"})
    with pytest.raises(Exception):
        m(torch.randn(2, 4))

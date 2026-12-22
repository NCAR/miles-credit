"""Regional ``torch.compile``: compile the model's blocks in place instead of the whole model.

``trainer.compile: true`` compiles the whole model with ``torch.compile(model)`` before it is wrapped. Under FSDP2
that breaks the graph at every FSDP unit (dynamo skips FSDP's hooks) and renames every state-dict key to
``_orig_mod.…``, which checkpoints, the EMA and model surgery do not expect.

A dict selects regional compile (the torchtitan pattern)::

    trainer:
      compile:
        enabled: true          # default true when the dict is given
        shard_units: true      # compile every block that opted into FSDP2 sharding (_fsdp2_shard)
        regions: [CrossEmbedLayer]   # and every module of these class names (exact match)
        fullgraph: false       # true: a graph break raises (use in probes to prove a region is break-free)
        mode: null             # torch.compile mode (e.g. "max-autotune-no-cudagraphs"); default mode when null
        backend: inductor
        cache_size_limit: null # torch._dynamo.config.cache_size_limit when set

Each selected module is compiled with ``nn.Module.compile`` (in place, so parameter and buffer names are unchanged)
and ``dynamic=False``. Under FSDP2 (:func:`credit.parallel.fsdp2.apply_fsdp2`) this runs after activation
checkpointing and before ``fully_shard``: a checkpointed block's inner module is compiled, so the checkpoint wrapper
and FSDP2's hooks stay eager around it and the recompute in backward calls the compiled forward. A module inside an
already selected module is not compiled again. Without FSDP2 (``data: none`` / ``ddp``) it runs in
``train_gen2.py`` before the model is wrapped.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

DEFAULTS = {
    "enabled": True,
    "shard_units": True,
    "regions": [],
    "fullgraph": False,
    "mode": None,
    "backend": "inductor",
    "cache_size_limit": None,
}


def parse_compile_conf(value):
    """``trainer.compile`` -> ``None`` (off), ``"whole"`` (``true``: the old whole-model compile) or the regional
    options (a dict, merged over :data:`DEFAULTS`)."""
    if value is None or value is False:
        return None
    if value is True:
        return "whole"
    if not isinstance(value, dict):
        raise TypeError(f"trainer.compile must be a bool or a dict, got {type(value).__name__}")
    unknown = set(value) - set(DEFAULTS)
    if "dynamic" in unknown:
        raise ValueError("trainer.compile: regional compile is always dynamic=False")
    if unknown:
        raise ValueError(f"trainer.compile: unknown keys {sorted(unknown)}; use {sorted(DEFAULTS)}")
    opts = {**DEFAULTS, **value}
    return opts if opts["enabled"] else None


def regional_compile_enabled(conf: dict) -> bool:
    return isinstance(parse_compile_conf((conf.get("trainer") or {}).get("compile", False)), dict)


def select_regions(model: nn.Module, opts: dict) -> list[tuple[str, nn.Module]]:
    """``(path, module)`` of the modules to compile: the FSDP2 shard units (when ``shard_units``) and the
    ``regions`` classes, outermost first; never a module inside another selected one, never a checkpoint wrapper
    itself (its inner module is selected instead)."""
    from credit.parallel.fsdp2 import _has_fsdp2_shard

    names = frozenset(opts.get("regions") or [])
    chosen: list[tuple[str, nn.Module]] = []
    for path, m in model.named_modules():
        if hasattr(m, "_checkpoint_wrapped_module"):
            continue
        if not ((opts.get("shard_units", True) and _has_fsdp2_shard(m)) or type(m).__name__ in names):
            continue
        if any(path == p or path.startswith(p + ".") for p, _ in chosen if p):
            continue
        chosen.append((path, m))
    if names:
        missing = sorted(names - {type(m).__name__ for _, m in model.named_modules()})
        if missing:
            logger.warning(f"compile: no modules of class {missing} found in the model")
    return chosen


def apply_regional_compile(model: nn.Module, opts: dict) -> list[str]:
    """Compile the selected modules in place (:func:`select_regions`); returns their paths."""
    if opts.get("cache_size_limit"):
        torch._dynamo.config.cache_size_limit = int(opts["cache_size_limit"])
    kwargs = {
        "dynamic": False,
        "fullgraph": bool(opts.get("fullgraph", False)),
        "backend": opts.get("backend") or "inductor",
    }
    if opts.get("mode"):
        kwargs["mode"] = opts["mode"]
    chosen = select_regions(model, opts)
    for _, m in chosen:
        m.compile(**kwargs)
    classes = sorted({type(m).__name__ for _, m in chosen})
    logger.info(f"compile: {len(chosen)} regions compiled in place ({', '.join(classes)}; {kwargs})")
    if not chosen:
        logger.warning("compile: regional compile is on but no module was selected")
    return [p for p, _ in chosen]

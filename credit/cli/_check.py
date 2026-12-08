"""``credit check`` — validate a config by resolving everything it names.

Static by default: every registry key is resolved, every block's ``args`` is
bound against its constructor signature, and the channel layout derived from
``data.source`` is cross-checked against the model geometry.  ``--deep`` also
instantiates the model, pre/postblocks, loss, and metrics, which needs the
scaler JSON to exist on disk.

Nothing here touches the network or reads training data, so it is safe to run
on a login node before submitting a job.

Findings carry a severity and, wherever the fix is unambiguous, the YAML to
apply.  Errors mean "this config will raise"; warnings mean "this will run but
probably not do what you meant".
"""

from __future__ import annotations

import argparse
import difflib
import inspect
import json
import os
import re
import sys
from dataclasses import dataclass, field

import yaml

from credit.config_paths import resolve_config_paths

from ._common import _PBS_DEFAULTS, _PBS_QUEUES, _nonblank, auto_mem, site_default_mem, torchrun_args_error

# Field types that reach the model as input but are never predicted — together
# they make up model.input_only_channels.
_INPUT_ONLY_FIELD_TYPES = ("dynamic_forcing", "static")

# Postblocks that synthesise a NEW variable rather than transforming existing
# ones.  BaseLoss scores these only if the same block also ran on the target
# twin — see _check_loss_pipeline.
_DIAGNOSTIC_POSTBLOCKS = frozenset({"geopotential_diagnostic", "mslp_diagnostic", "pressure_interp_diagnostic"})

# Postblocks that change a variable's units.  Whatever runs on the prediction
# must also run on the target twin or the loss compares mismatched units.
_UNIT_POSTBLOCKS = frozenset({"bridgescaler_transform", "exp_transform", "square_transform"})
# Lognormal / first-order physical-variance ratio above which an exp_transformed
# variable's inverse-variance weight is flagged (3x ~ a log variance of 0.9).
_LOG_VARIANCE_SPREAD_WARN = 3.0

# Model type that measures its channel counts and grid from the data.
_SIMPLE_MODEL = "wxformer_simple"

_GEN1_TRAINERS = frozenset({"era5", "era5-gen1", "era5-ensemble", "ensemble-gen1"})

# Trainer types that were removed, mapped to the replacement to suggest.
_REMOVED_TRAINERS = {
    "ensemble-gen2": (
        "trainer.type: gen2 with loss: {type: base, args: {training_loss: ring-crps, validation_loss: mae}} "
        "and trainer.ensemble_size set to the number of data-parallel ranks"
    ),
}

_KNOWN_TOP_LEVEL = frozenset(
    {
        "save_loc",
        "seed",
        "data",
        "data_valid",
        "validation_data",
        "preblocks",
        "postblocks",
        "trainer",
        "model",
        "loss",
        "metrics",
        "predict",
        "inference",
        "pbs",
        "slurm",
        "custom_objects",
    }
)

_ERROR, _WARN, _INFO = "error", "warning", "info"


# ---------------------------------------------------------------------------
# Findings
# ---------------------------------------------------------------------------


@dataclass
class _Finding:
    severity: str
    where: str  # dotted config path, e.g. "postblocks.per_step.scaler"
    message: str
    fix: str | None = None


@dataclass
class _Report:
    config_path: str
    findings: list[_Finding] = field(default_factory=list)

    def error(self, where: str, message: str, fix: str | None = None) -> None:
        self.findings.append(_Finding(_ERROR, where, message, fix))

    def warn(self, where: str, message: str, fix: str | None = None) -> None:
        self.findings.append(_Finding(_WARN, where, message, fix))

    def info(self, where: str, message: str, fix: str | None = None) -> None:
        self.findings.append(_Finding(_INFO, where, message, fix))

    def count(self, severity: str) -> int:
        return sum(1 for f in self.findings if f.severity == severity)

    def exit_code(self, strict: bool = False) -> int:
        if self.count(_ERROR):
            return 1
        if strict and self.count(_WARN):
            return 1
        return 0

    def to_dict(self) -> dict:
        return {
            "config": self.config_path,
            "errors": self.count(_ERROR),
            "warnings": self.count(_WARN),
            "findings": [
                {"severity": f.severity, "where": f.where, "message": f.message, "fix": f.fix} for f in self.findings
            ],
        }

    def render(self, stream=None) -> None:
        stream = stream or sys.stdout
        order = {_ERROR: 0, _WARN: 1, _INFO: 2}
        label = {_ERROR: "ERROR  ", _WARN: "WARNING", _INFO: "INFO   "}
        print(f"\ncredit check — {self.config_path}\n", file=stream)
        if not self.findings:
            print("  Everything resolves. No problems found.\n", file=stream)
            return
        for f in sorted(self.findings, key=lambda f: (order[f.severity], f.where)):
            print(f"  {label[f.severity]}  {f.where}", file=stream)
            for line in f.message.splitlines():
                print(f"            {line}", file=stream)
            if f.fix:
                fix_lines = f.fix.splitlines()
                print(f"       fix: {fix_lines[0]}", file=stream)
                for line in fix_lines[1:]:
                    print(f"            {line}", file=stream)
            print("", file=stream)
        n_err, n_warn = self.count(_ERROR), self.count(_WARN)
        verdict = "FAIL" if n_err else "OK"
        print(f"  {verdict}: {n_err} error(s), {n_warn} warning(s)\n", file=stream)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _suggest(key, candidates) -> str:
    """Return a ' Did you mean ...?' clause for a misspelled registry key."""
    matches = difflib.get_close_matches(str(key), [str(c) for c in candidates], n=1, cutoff=0.6)
    return f" Did you mean '{matches[0]}'?" if matches else ""


def _accepted_params(cls) -> list[str]:
    """Named (non-varargs) constructor parameters, minus ``self``."""
    sig = inspect.signature(cls.__init__)
    return [
        p.name for p in sig.parameters.values() if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]


def _bind_error(cls, args: dict | None) -> str | None:
    """Return the TypeError text if ``args`` do not bind to ``cls.__init__``, else None."""
    try:
        inspect.signature(cls.__init__).bind(None, **(args or {}))
    except TypeError as exc:
        return str(exc)
    return None


def _get(conf: dict, *path, default=None):
    """Nested lookup that treats an explicit YAML ``null`` as missing."""
    cur = conf
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return default if cur is None else cur


def _block_output_key(block: dict) -> str:
    """Which entry of the batch dict a postblock writes to.

    ``reconstruct`` names it ``out_key``; every transforming block names it
    ``key``.  Both default to ``y_processed``.
    """
    args = block.get("args") or {}
    return args.get("out_key") or args.get("key") or "y_processed"


def _awaits_preprocess(args: dict | None) -> str | None:
    """Return the scaler path if these args point at a scaler that is not fitted yet.

    Deep construction of such a block would fail with a FileNotFoundError that
    says nothing the missing-file warning has not already said, so callers skip
    it instead of emitting a second, noisier copy.
    """
    path = (args or {}).get("scaler_path")
    if isinstance(path, str) and path and not os.path.exists(os.path.expandvars(path)):
        return os.path.expandvars(path)
    return None


def _n_levels_for_source(src_conf: dict, model_levels) -> int | None:
    """Resolve a source's level count exactly as ChannelSchema.from_config does."""
    src_levels = src_conf.get("levels")
    return len(src_levels) if src_levels else model_levels


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------


def _load_config(path: str, rep: _Report) -> dict | None:
    if not os.path.isfile(path):
        rep.error("config", f"File not found: {os.path.abspath(path)}")
        return None
    try:
        # FullLoader (not safe_load) matches what train_gen2.py uses, so merge
        # keys and any other FullLoader-only syntax validate the same way here.
        with open(path) as handle:
            conf = yaml.load(handle, Loader=yaml.FullLoader)
    except yaml.YAMLError as exc:
        where = ""
        mark = getattr(exc, "problem_mark", None)
        if mark is not None:
            where = f" at line {mark.line + 1}, column {mark.column + 1}"
        rep.error("config", f"YAML failed to parse{where}: {exc}")
        return None
    if not isinstance(conf, dict):
        rep.error("config", f"Top level must be a mapping, got {type(conf).__name__}.")
        return None
    return conf


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------


def _is_data_fragment(conf: dict) -> bool:
    """True for a data-schema example that was never meant to train.

    Several configs under ``config/gen_2/examples`` document just the data
    section.  Reporting every missing training section on those is noise, so
    they get one note instead.
    """
    return "data" in conf and "model" not in conf and "trainer" not in conf


def _check_top_level(conf: dict, rep: _Report) -> None:
    if _is_data_fragment(conf):
        rep.info(
            "config",
            "Data-only fragment: no 'model' or 'trainer' section, so this cannot train as-is. "
            "Validating the data and pre/postblock sections only.",
        )
        return
    for key in ("save_loc", "data", "model", "trainer", "loss"):
        if key not in conf:
            rep.error(key, f"Required top-level section '{key}' is missing.")
    for key in conf:
        if key not in _KNOWN_TOP_LEVEL:
            rep.warn(key, f"Unrecognised top-level key '{key}' — it will be ignored.{_suggest(key, _KNOWN_TOP_LEVEL)}")


def _detect_generation(conf: dict, rep: _Report) -> str:
    trainer_type = _get(conf, "trainer", "type")
    if trainer_type in _GEN1_TRAINERS:
        rep.warn(
            "trainer.type",
            f"'{trainer_type}' is a gen1 trainer. credit check validates the gen2 pipeline; "
            "gen1-specific checks are skipped.",
            fix="Migrate with `credit convert -c <config>`, or keep gen1 and validate manually.",
        )
        return "gen1"
    return "gen2"


def _check_registry_keys(conf: dict, rep: _Report) -> None:
    """Resolve every ``type`` / ``dataset_type`` string against its registry."""
    from credit.datasets.gen_2.multi_source import _SOURCE_REGISTRY
    from credit.losses import _LOSS_REGISTRY
    from credit.models import _MODEL_REGISTRY, _MOVED_TO_CREDIT_ZOO, _moved_to_credit_zoo_message
    from credit.trainers import _TRAINER_REGISTRY

    # The loss section has two spellings: new-style `type:` + `args:`, and the
    # legacy flat form with `training_loss:` and no `type:`.  load_loss accepts
    # both, so require one of them rather than `type` specifically.
    loss_conf = conf.get("loss") or {}
    loss_type = loss_conf.get("type") or loss_conf.get("training_loss")
    loss_where = "loss.type" if "type" in loss_conf else "loss.training_loss"

    for where, value, registry in (
        ("model.type", _get(conf, "model", "type"), _MODEL_REGISTRY),
        ("trainer.type", _get(conf, "trainer", "type"), _TRAINER_REGISTRY),
        (loss_where, loss_type, _LOSS_REGISTRY),
    ):
        if value is None:
            rep.error(where, f"'{where}' is not set.", fix=f"Add one of: {', '.join(sorted(registry))}")
        elif where == "trainer.type" and value in _REMOVED_TRAINERS:
            rep.error(where, f"Trainer type '{value}' was removed.", fix=f"Use {_REMOVED_TRAINERS[value]}.")
        elif where == "model.type" and value in _MOVED_TO_CREDIT_ZOO and value not in registry:
            msg, _, snippet = _moved_to_credit_zoo_message(value).partition("\n\n")
            rep.error(where, msg, fix=f"Add to your config:\n{snippet}")
        elif value not in registry:
            rep.error(
                where,
                f"Unknown value '{value}'.{_suggest(value, registry)}",
                fix=f"Valid: {', '.join(sorted(registry))}",
            )

    for name, src in (_get(conf, "data", "source", default={}) or {}).items():
        where = f"data.source.{name}.dataset_type"
        dtype = (src or {}).get("dataset_type")
        if dtype is None:
            rep.error(where, "Source has no 'dataset_type'.", fix=f"Valid: {', '.join(sorted(_SOURCE_REGISTRY))}")
        elif dtype not in _SOURCE_REGISTRY:
            rep.error(
                where,
                f"Unknown dataset_type '{dtype}'.{_suggest(dtype, _SOURCE_REGISTRY)}",
                fix=f"Valid: {', '.join(sorted(_SOURCE_REGISTRY))}",
            )


def _check_data_sources(conf: dict, rep: _Report) -> None:
    from typing import get_args

    from credit.datasets.gen_2.base_dataset import VALID_FIELD_TYPES

    valid_field_types = set(get_args(VALID_FIELD_TYPES))
    sources = _get(conf, "data", "source", default={}) or {}
    if not sources:
        rep.error("data.source", "No data sources defined.")
        return

    for name, src in sources.items():
        src = src or {}
        base = f"data.source.{name}"

        # An empty list is NOT "all levels" — the dataset checks for the key's
        # presence, so `levels: []` silently selects zero levels.
        if "levels" in src and isinstance(src["levels"], list) and not src["levels"]:
            rep.error(
                f"{base}.levels",
                "`levels: []` selects ZERO levels. The dataset tests whether the 'levels' key is "
                "present, not whether it is non-empty, so an empty list is not the same as omitting it.",
                fix="Remove the key to take the dataset default, or list the levels explicitly.",
            )

        variables = src.get("variables") or {}
        if not variables:
            rep.error(f"{base}.variables", "Source defines no variables.")
        for field_type in variables:
            if field_type not in valid_field_types:
                rep.error(
                    f"{base}.variables.{field_type}",
                    f"Unknown field type '{field_type}'.{_suggest(field_type, valid_field_types)}",
                    fix=f"Valid: {', '.join(sorted(valid_field_types))}",
                )
        for field_type, grp in variables.items():
            if grp is None:
                continue  # explicit null disables the field
            # _register_field raises unless the group names at least one of these.
            if not grp.get("vars_3D") and not grp.get("vars_2D"):
                rep.error(
                    f"{base}.variables.{field_type}",
                    "Field defines neither vars_3D nor vars_2D.",
                    fix="Add vars_3D and/or vars_2D, or set the field to null to disable it.",
                )
            # `path` is read by _get_file_source for local datasets, and dataset
            # subclasses may read further keys of their own — so anything
            # unrecognised is a warning, not an error.
            for dim_key in grp:
                if dim_key not in ("vars_3D", "vars_2D", "path"):
                    rep.warn(
                        f"{base}.variables.{field_type}.{dim_key}",
                        f"Unrecognised key '{dim_key}' — ignored unless this dataset type reads it."
                        f"{_suggest(dim_key, ['vars_3D', 'vars_2D', 'path'])}",
                    )
            # 3D variables need a vertical coordinate name to select against.
            if (grp.get("vars_3D") or []) and "level_coord" not in src:
                rep.warn(
                    f"{base}.level_coord",
                    "Source has 3D variables but no 'level_coord'; the dataset may not know which "
                    "coordinate to select levels from.",
                    fix="Add level_coord (e.g. 'level' for pressure levels, 'hybrid' for model levels).",
                )

    # gen2 is 1-indexed: forecast_len 0 is the gen1 spelling of a single step.
    fl = _get(conf, "data", "forecast_len")
    if fl == 0:
        rep.error(
            "data.forecast_len",
            "forecast_len: 0 is gen1 semantics. In gen2, 1 means a single step.",
            fix="forecast_len: 1",
        )
    elif fl is None:
        rep.error("data.forecast_len", "Not set; the gen2 trainer reads it with no default.", fix="forecast_len: 1")

    frames = _get(conf, "model", "frames")
    history_len = _get(conf, "data", "history_len", default=1)
    if frames is not None and history_len is not None and frames != history_len:
        rep.warn(
            "model.frames",
            f"model.frames ({frames}) != data.history_len ({history_len}); the model expects as many "
            "input time steps as the dataset supplies.",
            fix=f"model.frames: {history_len}",
        )


def _check_validation_data(conf: dict, rep: _Report) -> None:
    """load_dataset rejects a validation block that is missing keys ``data`` has."""
    valid = conf.get("validation_data") or conf.get("data_valid")
    if not valid:
        return
    if "data_valid" in conf and "validation_data" not in conf:
        rep.warn(
            "data_valid",
            "The gen2 loader reads 'validation_data'; 'data_valid' alone is ignored and validation "
            "will silently reuse the training range.",
            fix="Rename the section to 'validation_data'.",
        )
        return
    missing = sorted(set(conf.get("data") or {}) - set(valid) - {"source"})
    if missing:
        rep.error(
            "validation_data",
            f"Missing key(s) that data defines: {missing}. Partial validation blocks are rejected "
            "rather than silently merged.",
            fix=f"Add {missing} to validation_data, or delete the section to reuse data.",
        )


def _check_blocks(conf: dict, rep: _Report, deep: bool) -> None:
    """Resolve and signature-check every pre/postblock."""
    from credit.postblock import _POSTBLOCK_REGISTRY, _load_postblock_entry
    from credit.preblock import _PREBLOCK_REGISTRY, _load_preblock_entry

    specs = (
        ("preblocks", ("ic_only", "per_step"), _PREBLOCK_REGISTRY, _load_preblock_entry),
        ("postblocks", ("per_step", "post_rollout"), _POSTBLOCK_REGISTRY, _load_postblock_entry),
    )
    for top, valid_sections, registry, loader in specs:
        cfg = conf.get(top) or {}
        if not isinstance(cfg, dict):
            rep.error(top, f"Expected a mapping of sections, got {type(cfg).__name__}.")
            continue
        for section in cfg:
            if section not in valid_sections:
                rep.error(
                    f"{top}.{section}",
                    f"Unknown section '{section}'.{_suggest(section, valid_sections)} "
                    "(The old flat block format is no longer accepted.)",
                    fix=f"Move these blocks under one of: {', '.join(valid_sections)}",
                )
        for section in valid_sections:
            for name, block in (cfg.get(section) or {}).items():
                where = f"{top}.{section}.{name}"
                if not isinstance(block, dict) or "type" not in block:
                    rep.error(where, "Block has no 'type'.")
                    continue
                btype = block["type"]
                if btype not in registry:
                    rep.error(
                        where,
                        f"Unknown {top[:-1]} type '{btype}'.{_suggest(btype, registry)}",
                        fix=f"Valid: {', '.join(sorted(registry))}",
                    )
                    continue
                try:
                    cls = loader(btype)
                except ImportError as exc:
                    rep.error(where, f"'{btype}' could not be imported (missing optional dependency): {exc}")
                    continue
                err = _bind_error(cls, block.get("args"))
                if err:
                    rep.error(
                        where,
                        f"'{btype}' {err}",
                        fix=f"Accepted args: {', '.join(_accepted_params(cls))}",
                    )
                elif deep and not _awaits_preprocess(block.get("args")):
                    try:
                        cls(**(block.get("args") or {}))
                    except Exception as exc:  # noqa: BLE001 — surfacing any construction failure is the point
                        rep.error(where, f"'{btype}' failed to construct: {type(exc).__name__}: {exc}")

    _check_scaler_paths_unique(conf, rep)
    _check_scaler_spatial_variables_consistent(conf, rep)
    _check_conservation_units(conf, rep)


# Conservation postblocks whose unit args take a fixed set of strings, as
# {registry types: (class attribute holding the allowed values, unit args)}.
_CONSERVATION_UNIT_ARGS = {
    ("global_water_fixer", "GlobalWaterFixer"): ("GlobalWaterFixer", "_WATER_UNITS", ("precip_units", "evapor_units")),
    ("global_energy_fixer_net", "GlobalNetEnergyFixer"): ("GlobalNetEnergyFixer", "_FLUX_UNITS", ("flux_units",)),
}


def _check_conservation_units(conf: dict, rep: _Report) -> None:
    """Validate the unit strings of the conservation fixers.

    A wrong unit silently rescales a budget term by a factor of ``N_seconds``
    or ``RHO_WATER``, so the fixer "corrects" toward the wrong budget instead of
    failing. The constructors reject unknown strings, but only ``--deep``
    constructs blocks (and that needs the statics file), so check them here.
    """
    from credit.postblock import conservation

    for types, (cls_name, attr, arg_names) in _CONSERVATION_UNIT_ARGS.items():
        allowed = getattr(getattr(conservation, cls_name), attr)
        for where, args in _iter_bridgescaler_blocks(conf, "postblocks", ("per_step", "post_rollout"), types):
            for arg in arg_names:
                if arg in args and args[arg] not in allowed:
                    rep.error(
                        f"{where}.args.{arg}",
                        f"Unknown {arg} {args[arg]!r}.{_suggest(str(args[arg]), allowed)}",
                        fix=f"Valid: {', '.join(repr(u) for u in allowed)}",
                    )


def _iter_bridgescaler_blocks(
    conf: dict, top: str, sections: tuple[str, ...], types: tuple[str, ...] = ("bridgescaler_transform",)
):
    """Yield (where, args) for every block under `top` whose type is in `types`."""
    for section in sections:
        for name, block in ((conf.get(top) or {}).get(section) or {}).items():
            if isinstance(block, dict) and block.get("type") in types:
                yield f"{top}.{section}.{name}", (block.get("args") or {})


def _resolve_scaler_path(path) -> str | None:
    if not isinstance(path, str) or not path:
        return None
    return os.path.realpath(os.path.expanduser(os.path.expandvars(path)))


def _check_scaler_spatial_variables_consistent(conf: dict, rep: _Report) -> None:
    """A scaler's `spatial_variables` must match between its preblock (fit) and
    postblock (apply) blocks.

    `credit preprocess` fits grid-wise (per-gridpoint) statistics only for the
    variables named in the preblock's `spatial_variables` — anything else is fit
    per-level. If the postblock applying that same scaler names a variable under
    `spatial_variables` that the preblock didn't, the postblock flattens it to
    `n_lat * n_lon` columns before calling the scaler, which no longer matches
    the fitted column count and raises at runtime on the very first batch.
    `flatten_to_tensor` forward-scales with its `scaler_path` too, so it is held
    to the same rule.
    """
    preblock_specs: dict[str, tuple[str, set]] = {}
    for where, args in _iter_bridgescaler_blocks(conf, "preblocks", ("ic_only", "per_step")):
        resolved = _resolve_scaler_path(args.get("scaler_path"))
        if resolved is not None:
            preblock_specs[resolved] = (where, set(args.get("spatial_variables") or []))

    for where, args in _iter_bridgescaler_blocks(
        conf, "postblocks", ("per_step", "post_rollout"), types=("bridgescaler_transform", "flatten_to_tensor")
    ):
        resolved = _resolve_scaler_path(args.get("scaler_path"))
        if resolved is None or resolved not in preblock_specs:
            continue
        pre_where, pre_spatial = preblock_specs[resolved]
        post_spatial = set(args.get("spatial_variables") or [])
        if pre_spatial != post_spatial:
            rep.error(
                where,
                f"'spatial_variables' does not match the preblock that fits this scaler ('{pre_where}'): "
                f"preblock has {sorted(pre_spatial)}, this block has {sorted(post_spatial)}. A variable fit "
                "per-level but applied grid-wise (or vice versa) fails the scaler's column-count check at runtime.",
                fix=f"Set 'spatial_variables' to match '{pre_where}': {sorted(pre_spatial)}",
            )


def _check_scaler_paths_unique(conf: dict, rep: _Report) -> None:
    """Ensure no two bridgescaler_transform preblocks share a scaler_path.

    `credit preprocess` fits and saves each scaler block to its own scaler_path;
    two blocks pointing at the same file would overwrite each other, and training
    would then load the same (single-scaler-type) file for both groups.
    """
    seen: dict[str, str] = {}
    for section in ("ic_only", "per_step"):
        for name, block in ((conf.get("preblocks") or {}).get(section) or {}).items():
            if not isinstance(block, dict) or block.get("type") != "bridgescaler_transform":
                continue
            path = (block.get("args") or {}).get("scaler_path")
            if not isinstance(path, str) or not path:
                continue
            # Normalize aggressively so `~/x.json`, `$HOME/x.json`, and relative
            # spellings of the same file all collide.
            resolved = os.path.realpath(os.path.expanduser(os.path.expandvars(path)))
            where = f"preblocks.{section}.{name}"
            if resolved in seen:
                rep.error(
                    where,
                    f"scaler_path '{path}' is also used by '{seen[resolved]}'. Each bridgescaler_transform "
                    "block must use a distinct scaler_path, or preprocess overwrites one with the other.",
                    fix="Give each scaler preblock its own scaler_path.",
                )
            else:
                seen[resolved] = where


def _check_model(conf: dict, rep: _Report, deep: bool) -> None:
    from credit.models import _MODEL_REGISTRY, _load_model_entry

    mconf = dict(conf.get("model") or {})
    mtype = mconf.pop("type", None)
    if mtype not in _MODEL_REGISTRY:
        return  # already reported by _check_registry_keys
    mconf.pop("post_conf", None)  # gen1 leftover; train_gen2 strips it with a warning
    try:
        cls, _msg = _load_model_entry(mtype)
    except ImportError as exc:
        rep.error("model.type", f"'{mtype}' could not be imported: {exc}")
        return
    err = _bind_error(cls, mconf)
    if err:
        rep.error("model", f"'{mtype}' {err}", fix=f"Accepted keys: {', '.join(_accepted_params(cls))}")
        return
    # cubed_wxformer builds its HaloExchange when halo_size > 0 and the adjacency
    # file resolves (explicit path, or auto-detected next to se_index_path); with
    # halo_geometry "scrip" (default) the halo then needs the SE grid's SCRIP file.
    if mtype == "cubed_wxformer":
        geometry = mconf.get("halo_geometry", "scrip")
        if geometry not in ("scrip", "linear"):
            rep.error(
                "model.halo_geometry",
                f"halo_geometry must be 'scrip' or 'linear', got {geometry!r}.",
                fix="Use 'scrip' (true grid geometry, needs scrip_path) or 'linear' (no SCRIP file).",
            )
        elif geometry == "scrip" and mconf.get("halo_size", 6) > 0 and not mconf.get("scrip_path"):
            se_index = os.path.expandvars(str(mconf.get("se_index_path") or ""))
            stem = os.path.splitext(os.path.basename(se_index))[0].replace("se_index", "se_face_adjacency")
            adjacency = mconf.get("adjacency_path") or os.path.join(os.path.dirname(se_index), stem + ".npz")
            if os.path.exists(os.path.expandvars(str(adjacency))):
                rep.error(
                    "model.scrip_path",
                    "cubed_wxformer's halo exchange (halo_geometry: scrip) needs the SE grid's SCRIP file to "
                    "place ghost cells, but scrip_path is unset.",
                    fix="Set model.scrip_path to the SCRIP file se_index was built from "
                    "(ne120: .../inputdata/share/scripgrids/ne120np4_pentagons_100310.nc), "
                    "or set halo_geometry: linear, or halo_size: 0.",
                )
    if deep:
        try:
            model = cls(**mconf)
            if getattr(model, "needs_materialize", False):
                _materialize_for_check(conf, model)
        except Exception as exc:  # noqa: BLE001
            rep.error("model", f"'{mtype}' failed to construct: {type(exc).__name__}: {exc}")


def _materialize_for_check(conf: dict, model) -> None:
    """Build and run a data-sized model on zeros shaped like the configured data.

    The real grid is unknown without reading data, so use the configured
    ``image_height``/``image_width`` if present, else one padding multiple.
    """
    import torch

    shapes = _simple_model_shapes(conf)
    if shapes is None:
        return
    n_in, frames, n_out = shapes
    mconf = conf.get("model") or {}
    height = mconf.get("image_height") or model.divisor
    width = mconf.get("image_width") or model.divisor
    with torch.no_grad():
        model.materialize(torch.zeros(1, n_in, frames, height, width), torch.zeros(1, n_out, 1, height, width))
        model(torch.zeros(1, n_in, frames, height, width))


def _check_model_geometry(conf: dict, rep: _Report) -> None:
    """Check that the padded grid survives every downsample + window partition.

    CrossFormer-family models stride the grid down once per stage and then
    partition each stage into local and global attention windows.  A grid that
    is not divisible at some stage fails deep inside the forward pass with an
    opaque reshape error, so it is worth catching here.
    """
    mconf = conf.get("model") or {}
    if mconf.get("type") == _SIMPLE_MODEL:
        _check_simple_model_geometry(conf, rep)
        return
    height, width = mconf.get("image_height"), mconf.get("image_width")
    strides = mconf.get("cross_embed_strides")
    if not strides:
        return

    # CrossFormer-family models are hard-wired to 4 stages: each per-stage list
    # is broadcast with cast_tuple(x, 4), which leaves a wrong-length list alone
    # and then trips a bare `assert len(...) == 4` with no message.
    for key in (
        "dim",
        "depth",
        "global_window_size",
        "local_window_size",
        "cross_embed_kernel_sizes",
        "cross_embed_strides",
    ):
        value = mconf.get(key)
        if isinstance(value, list) and len(value) != 4:
            rep.error(
                f"model.{key}",
                f"model.{key} has {len(value)} entries; CrossFormer-family models require exactly 4 "
                "(one per stage). A scalar is broadcast to all 4, but a list is not padded.",
                fix=f"Give {key} 4 entries, or a single scalar to use for every stage.",
            )

    # Both decoder branches build their upsample blocks as
    # UpBlock*(..., out_ch=last_dim // 2**k, num_groups=dim[0]) for k = 1, 2, 3,
    # and nn.GroupNorm requires num_groups to divide the channel count.  The
    # tightest case is the narrowest block, last_dim // 8.
    dim = mconf.get("dim")
    dim = [dim] * 4 if isinstance(dim, int) else dim
    if isinstance(dim, list) and len(dim) == 4 and all(isinstance(d, int) for d in dim):
        narrowest = dim[-1] // 8
        if narrowest == 0 or narrowest % dim[0]:
            rep.error(
                "model.dim",
                f"The decoder normalises its narrowest upsample block ({dim[-1]} // 8 = {narrowest} "
                f"channels) into dim[0] = {dim[0]} GroupNorm groups, but {dim[0]} does not divide "
                f"{narrowest}. The model will not construct.",
                fix=(
                    f"Use a pyramid dim so dim[0] divides dim[-1]//8 — e.g. "
                    f"[{max(dim[-1] // 8, 1)}, {max(dim[-1] // 4, 1)}, {max(dim[-1] // 2, 1)}, {dim[-1]}]."
                ),
            )

    if not (isinstance(height, int) and isinstance(width, int)):
        return

    pad = mconf.get("padding_conf") or {}
    pad_lat = list(pad.get("pad_lat") or [0, 0]) if pad.get("activate") else [0, 0]
    pad_lon = list(pad.get("pad_lon") or [0, 0]) if pad.get("activate") else [0, 0]
    padded_h, padded_w = height + sum(pad_lat), width + sum(pad_lon)

    global_ws = mconf.get("global_window_size") or []
    local_ws = mconf.get("local_window_size")

    kernels = mconf.get("cross_embed_kernel_sizes") or []
    bad = _first_indivisible_stage(padded_h, padded_w, strides, kernels, global_ws, local_ws)
    if bad is None:
        return
    stage, stage_h, stage_w, wname, wsize = bad

    # Search for the smallest symmetric extra padding that clears every stage.
    # Cheaper and more reliable than deriving a closed form, since the stage
    # sizes come from a floor-chain rather than exact division.
    suggestion = None
    for extra_h in range(0, 1024):
        for extra_w in range(0, 1024):
            if (
                _first_indivisible_stage(padded_h + extra_h, padded_w + extra_w, strides, kernels, global_ws, local_ws)
                is None
            ):
                suggestion = (extra_h, extra_w)
                break
        if suggestion:
            break

    fix = None
    if suggestion:
        extra_h, extra_w = suggestion
        parts = []
        for pad_key, raw, cur, extra in (
            ("pad_lat", height, pad_lat, extra_h),
            ("pad_lon", width, pad_lon, extra_w),
        ):
            if extra:
                total = sum(cur) + extra
                parts.append(f"{pad_key}: [{total // 2}, {total - total // 2}]  # {raw} + {total}")
        if not pad.get("activate") and parts:
            parts.append("padding_conf.activate: true")
        fix = "\n".join(parts) or None

    rep.error(
        "model.padding_conf",
        f"Stage {stage} of the encoder is {stage_h}x{stage_w}, which is not divisible by "
        f"{wname} = {wsize}. Window attention reshapes that stage with einops and will fail with "
        f'"can\'t divide axis of length {stage_h if stage_h % wsize else stage_w} in chunks of {wsize}". '
        f"(Grid {height}x{width} padded to {padded_h}x{padded_w}; each stage is "
        "floor((n + 2*((k-s)//2) - k)/s) + 1, not an exact halving.)",
        fix=fix,
    )


def _is_wxformer(mtype) -> bool:
    """Whether ``model.type`` builds ``credit.models.wxformer.crossformer.CrossFormer`` (or a subclass), the only
    model that implements ``padding_conf.refresh_lon_halo``."""
    from credit.models import _MODEL_REGISTRY, _load_model_entry

    if mtype not in _MODEL_REGISTRY:
        return False
    try:
        from credit.models.wxformer.crossformer import CrossFormer

        cls, _msg = _load_model_entry(mtype)
    except ImportError:
        return False
    return isinstance(cls, type) and issubclass(cls, CrossFormer)


def _check_padding_conf(conf: dict, rep: _Report) -> None:
    """Validate ``padding_conf.refresh_lon_halo`` and the pole flip (``pole_flip_vars`` / ``pole_flip_offsets``).

    Without this the constraints surface only at model construction (or, for a non-WXFormer model, never:
    ``TensorPadding`` takes ``refresh_lon_halo`` through ``**kwargs`` and the model ignores it).
    """
    mconf = conf.get("model") or {}
    pad = mconf.get("padding_conf") or {}
    if not pad:
        return
    where = "model.padding_conf"
    mode = pad.get("mode", "earth")
    active = bool(pad.get("activate"))

    if pad.get("refresh_lon_halo"):
        mtype = mconf.get("type")
        if not _is_wxformer(mtype):
            rep.error(
                f"{where}.refresh_lon_halo",
                f"refresh_lon_halo is only implemented by WXFormer (wxformer / wxformer_base); model type "
                f"{mtype!r} would ignore it.",
                fix="Remove refresh_lon_halo, or use model.type: wxformer_base.",
            )
        if not active:
            rep.warn(
                f"{where}.refresh_lon_halo", "refresh_lon_halo has no effect while padding_conf.activate is false."
            )
        if mode != "earth":
            rep.error(f"{where}.refresh_lon_halo", f"refresh_lon_halo needs mode: earth (got {mode!r}).")
        from credit.boundary_padding import DEFAULT_PAD_LON

        omitted = pad.get("pad_lon") is None
        pad_lon = list(DEFAULT_PAD_LON) if omitted else pad["pad_lon"]
        pad_lon = [pad_lon, pad_lon] if isinstance(pad_lon, int) else list(pad_lon)
        default_note = f" (pad_lon is omitted, so TensorPadding's default {pad_lon} applies)" if omitted else ""
        if len(pad_lon) != 2 or pad_lon[0] != pad_lon[1]:
            rep.error(
                f"{where}.pad_lon",
                f"refresh_lon_halo needs a symmetric pad_lon, got {pad_lon}{default_note}.",
                fix="Use the same halo on both sides, e.g. pad_lon: [16, 16].",
            )
        else:
            from credit.models.wxformer.lon_halo import lon_halo_reduction

            strides = mconf.get("cross_embed_strides", (4, 2, 2, 2))
            r = lon_halo_reduction(strides, int(mconf.get("patch_height", 1)), int(mconf.get("patch_width", 1)))
            width = mconf.get("image_width")
            bad = [f"pad_lon ({pad_lon[0]})"] if pad_lon[0] % r else []
            if isinstance(width, int) and width % r:
                bad.append(f"image_width ({width})")
            if bad:
                rep.error(
                    f"{where}.pad_lon",
                    f"refresh_lon_halo needs {' and '.join(bad)} to divide by {r}, the total longitude "
                    f"downsampling (product of cross_embed_strides {strides}, times patch_width when the cube "
                    f"embedding is on): the halo must be a whole number of columns at every stage{default_note}.",
                    fix=f"Use a pad_lon that is a multiple of {r}, e.g. pad_lon: [{max(r, pad_lon[0] // r * r)}, "
                    f"{max(r, pad_lon[0] // r * r)}].",
                )

    names = pad.get("pole_flip_vars")
    if not names:
        return
    if mode != "earth":
        rep.error(f"{where}.pole_flip_vars", f"pole_flip_vars needs mode: earth (got {mode!r}).")
    if "pole_flip_channels" in pad:
        rep.error(f"{where}.pole_flip_vars", "Give pole_flip_vars or pole_flip_channels, not both.")
    if isinstance(names, str):
        rep.error(f"{where}.pole_flip_vars", "pole_flip_vars must be a list of variable keys.")
        return
    try:
        from credit.datasets.gen_2.channel_utils import ChannelSchema, _layout_to_channel_map

        schema = ChannelSchema.load_or_from_config(conf)
    except Exception as exc:  # noqa: BLE001
        schema = None
        rep.warn(f"{where}.pole_flip_vars", f"Could not build the channel schema to check the variables: {exc}")
    if schema is not None:
        inputs = _layout_to_channel_map(schema.input_layout)
        for name in names:
            if name not in inputs:
                rep.error(
                    f"{where}.pole_flip_vars",
                    f"{name!r} is not a model input variable.",
                    fix=_suggest(name, list(inputs)).strip() or None,
                )
    offsets = pad.get("pole_flip_offsets", "auto")
    if offsets == "auto":
        from credit.boundary_padding import _find_input_scaler_paths

        if not _find_input_scaler_paths(conf.get("preblocks") or {}):
            rep.error(
                f"{where}.pole_flip_offsets",
                "pole_flip_offsets: auto (the default) reads 2 mu / sigma from an input bridgescaler_transform "
                "preblock, but none scales the input.",
                fix="Add the input scaler preblock, or give pole_flip_offsets as a dict {var_key: offsets} "
                "(0 for zero-mean channels).",
            )
    elif isinstance(offsets, dict):
        extra = [k for k in offsets if k not in names]
        if extra:
            rep.warn(f"{where}.pole_flip_offsets", f"Offsets for variables not in pole_flip_vars are ignored: {extra}")
    elif not isinstance(offsets, (int, float)):
        rep.error(
            f"{where}.pole_flip_offsets",
            f"pole_flip_offsets must be 'auto', a number or a dict {{var_key: offsets}}, got {type(offsets).__name__}.",
        )


def _simple_model_shapes(conf: dict) -> tuple[int, int, int] | None:
    """``(input channels per frame, frames, output channels)`` derived from ``data``.

    Mirrors what ``wxformer_simple`` measures from the first preprocessed batch.
    """
    from credit.datasets.gen_2.channel_utils import ChannelSchema

    try:
        schema = ChannelSchema.from_config(conf)
    except (KeyError, ValueError):
        return None  # _check_channel_schema reports why
    frames = max((e["n_time"] for e in schema.input_layout), default=1)
    n_in = sum(e["n_levels"] for e in schema.input_layout)
    n_out = sum(e["n_levels"] for e in schema.target_layout)
    return n_in, frames, n_out


def _check_simple_model_geometry(conf: dict, rep: _Report) -> None:
    """wxformer_simple: validate the architecture and report what it will measure.

    The grid size is unknown until the first batch, so the useful static facts are
    whether the architecture constructs at all, which multiple the padded grid must
    reach, and — when the grid size is known from leftover keys — the padding it
    will pick.
    """
    from credit.models.wxformer.wxformer_simple import DATA_DERIVED_KEYS, WXFormerSimple, resolve_padding

    mconf = {k: v for k, v in (conf.get("model") or {}).items() if k not in ("type", "post_conf")}
    sources = _get(conf, "data", "source", default={}) or {}
    levels_used = any(not (src or {}).get("levels") for src in sources.values())
    legacy = sorted(k for k in mconf if k in DATA_DERIVED_KEYS and not (k == "levels" and levels_used))
    if legacy:
        rep.warn(
            "model",
            f"wxformer_simple measures {', '.join(legacy)} from the data; these keys are ignored "
            "(apart from being checked against the data when the model is built).",
            fix="Delete them from the model block.",
        )
    try:
        model = WXFormerSimple(**{k: v for k, v in mconf.items() if k not in DATA_DERIVED_KEYS})
    except (TypeError, ValueError) as exc:
        rep.error("model", str(exc))
        return

    stages = model.stages
    rep.info(
        "model",
        "wxformer_simple encoder stages: dim "
        + "/".join(str(s["dim"]) for s in stages)
        + f", depth {stages[0]['depth']} each, global windows "
        + "/".join(str(s["global_window_size"]) for s in stages)
        + f", local window {stages[0]['local_window_size']}, stage-0 kernels {stages[0]['cross_embed_kernel_sizes']} "
        + f"(later stages {stages[1]['cross_embed_kernel_sizes']}), stride {stages[0]['stride']}.",
    )
    shapes = _simple_model_shapes(conf)
    if shapes:
        n_in, frames, n_out = shapes
        rep.info(
            "model",
            f"wxformer_simple will measure {n_in} input channel(s) x {frames} frame(s) -> {n_out} output "
            f"channel(s), and pad the grid to a multiple of {model.divisor}.",
        )
    height, width = mconf.get("image_height"), mconf.get("image_width")
    if isinstance(height, int) and isinstance(width, int):
        try:
            pad_lat, pad_lon = resolve_padding(height, width, model.divisor, model.arch["padding"])
        except ValueError as exc:
            rep.error("model.padding", str(exc))
        else:
            rep.info(
                "model.padding",
                f"A {height}x{width} grid will be padded by lat {pad_lat} / lon {pad_lon} to "
                f"{height + sum(pad_lat)}x{width + sum(pad_lon)}.",
            )


def _first_indivisible_stage(height, width, strides, kernels, global_ws, local_ws):
    """Walk the encoder stages; return the first that a window size cannot tile.

    Stage sizes follow the real ``CrossEmbedLayer`` convolutions
    (``padding=(kernel - stride) // 2``), which floor rather than halve exactly —
    so an odd input can still land on a clean stage size.

    Returns ``(stage_index, h, w, window_name, window_size)`` or None.
    """
    cur_h, cur_w = height, width
    for i, stride in enumerate(strides):
        stage_kernels = kernels[i] if i < len(kernels) else None
        if isinstance(stage_kernels, int):
            stage_kernels = [stage_kernels]
        if not stage_kernels:
            stage_kernels = [stride * 2]  # only the stride matters when unspecified
        kernel = sorted(stage_kernels)[0]
        pad = (kernel - stride) // 2
        cur_h = (cur_h + 2 * pad - kernel) // stride + 1
        cur_w = (cur_w + 2 * pad - kernel) // stride + 1
        if cur_h < 1 or cur_w < 1:
            return (i, cur_h, cur_w, "stage size", 1)
        for wname, wsize in (
            ("global_window_size", global_ws[i] if i < len(global_ws) else None),
            ("local_window_size", local_ws),
        ):
            if isinstance(wsize, int) and wsize > 1 and (cur_h % wsize or cur_w % wsize):
                return (i, cur_h, cur_w, wname, wsize)
    return None


def _check_channel_counts(conf: dict, rep: _Report) -> None:
    """Cross-check model channel counts against the variables actually configured.

    CrossFormer computes ``channels*levels + surface_channels + input_only_channels``
    for its input width, so a mismatch here is a guaranteed shape error at the
    first forward pass.
    """
    mconf = conf.get("model") or {}
    sources = _get(conf, "data", "source", default={}) or {}
    if not sources or not mconf:
        return
    model_levels = mconf.get("levels")

    level_counts, n_prog_3d, n_prog_2d, n_input_only, n_diagnostic = set(), 0, 0, 0, 0
    for src in sources.values():
        src = src or {}
        variables = src.get("variables") or {}
        n_lev = _n_levels_for_source(src, model_levels)
        prog = variables.get("prognostic") or {}
        if prog.get("vars_3D"):
            if not n_lev:
                return  # unresolvable level count — _check_data_sources already flagged it
            level_counts.add(n_lev)
        n_prog_3d += len(prog.get("vars_3D") or [])
        n_prog_2d += len(prog.get("vars_2D") or [])
        for field_type in _INPUT_ONLY_FIELD_TYPES:
            grp = variables.get(field_type) or {}
            n_input_only += len(grp.get("vars_3D") or []) * (n_lev or 0) + len(grp.get("vars_2D") or [])
        diag = variables.get("diagnostic") or {}
        n_diagnostic += len(diag.get("vars_3D") or []) * (n_lev or 0) + len(diag.get("vars_2D") or [])

    if len(level_counts) == 1:
        (resolved,) = level_counts
        if model_levels is not None and resolved != model_levels:
            rep.error(
                "model.levels",
                f"model.levels is {model_levels} but the data sources resolve to {resolved} level(s).",
                fix=f"model.levels: {resolved}  (or change data.source.<name>.levels)",
            )
    elif len(level_counts) > 1:
        rep.info("model.levels", f"Sources use differing level counts {sorted(level_counts)}; skipping the check.")

    for key, expected, explanation in (
        ("channels", n_prog_3d, "3D prognostic variables"),
        ("surface_channels", n_prog_2d, "2D prognostic variables"),
        ("input_only_channels", n_input_only, "dynamic_forcing + static channels"),
        ("output_only_channels", n_diagnostic, "diagnostic channels"),
    ):
        configured = mconf.get(key)
        if configured is not None and configured != expected:
            rep.error(
                f"model.{key}",
                f"model.{key} is {configured} but the config defines {expected} {explanation}.",
                fix=f"{key}: {expected}",
            )


def _check_plot_denorm_ready(conf: dict, rep: _Report) -> None:
    """Note when ``credit plot --denorm`` would have nothing to denormalize with.

    ``--denorm`` needs an inverse ``bridgescaler_transform`` acting on ``y_processed`` or an
    ``era5_normalizer`` preblock; the rule lives in ``credit.cli._plot._denorm_block_confs`` so the
    two cannot drift apart. This is INFO, not a warning: ``--denorm`` is an optional quick-look flag,
    and a config that trains in normalized space is valid, so it must not fail ``--strict``.
    """
    from ._plot import _denorm_block_confs

    try:
        _denorm_block_confs(conf)
    except ValueError as exc:
        rep.info(
            "postblocks.per_step",
            "`credit plot --denorm` cannot convert model output to physical units (optional; training is unaffected).",
            fix=str(exc),
        )


def _check_loss_pipeline(conf: dict, rep: _Report) -> None:
    """Check the postblock chain against what BaseLoss needs to score.

    BaseLoss compares ``y_processed`` (prediction chain) with
    ``y_target_processed`` (target twin).  The twin has to exist and has to
    apply the same unit-changing blocks, or the two sides are not comparable.
    """
    if _get(conf, "loss", "type") != "base":
        return
    per_step = _get(conf, "postblocks", "per_step", default={}) or {}

    pred_chain, twin_chain = {}, {}
    for name, block in per_step.items():
        if not isinstance(block, dict) or "type" not in block:
            continue
        (twin_chain if _block_output_key(block) == "y_target_processed" else pred_chain)[name] = block

    if not twin_chain:
        rep.error(
            "postblocks.per_step",
            "BaseLoss scores y_processed against y_target_processed, but no postblock produces y_target_processed.",
            fix=(
                "reconstruct_target:\n"
                "  type: reconstruct\n"
                "  args: {in_key: 'y', out_key: 'y_target_processed'}\n"
                "then mirror the prediction chain with key: 'y_target_processed'."
            ),
        )
    else:
        # The twin must apply the same unit transforms, else e.g. a log-space
        # target is compared against an exponentiated prediction.
        pred_units = {b["type"] for b in pred_chain.values() if b["type"] in _UNIT_POSTBLOCKS}
        twin_units = {b["type"] for b in twin_chain.values() if b["type"] in _UNIT_POSTBLOCKS}
        for missing in sorted(pred_units - twin_units):
            rep.error(
                "postblocks.per_step",
                f"'{missing}' runs on the prediction but not on the target twin, so the two sides "
                "of the loss end up in different units.",
                fix=f"Add a '{missing}' block with the same args plus key: 'y_target_processed'.",
            )

    # detach defaults to True, which silently severs the graph: training runs,
    # the loss is finite, and no gradient ever reaches the model.
    for name, block in pred_chain.items():
        if block["type"] == "reconstruct" and (block.get("args") or {}).get("detach", True):
            rep.error(
                f"postblocks.per_step.{name}",
                "reconstruct defaults to detach: true. BaseLoss scores the reconstructed output, so "
                "the gradient never reaches the model — training runs but learns nothing.",
                fix="args:\n  detach: false",
            )

    # Computed diagnostics are scored only if the same block also ran on the twin.
    include_computed = _get(conf, "loss", "args", "include_computed_diagnostics", default=True)
    if include_computed:
        twin_types = {b["type"] for b in twin_chain.values()}
        for name, block in pred_chain.items():
            if block["type"] in _DIAGNOSTIC_POSTBLOCKS and block["type"] not in twin_types:
                rep.error(
                    f"postblocks.per_step.{name}",
                    f"'{block['type']}' adds a computed diagnostic to y_processed, and "
                    "loss.args.include_computed_diagnostics is true, so BaseLoss will look for the "
                    "same variable in y_target_processed and raise a KeyError.",
                    fix=(
                        f"Add a second '{block['type']}' block with key: 'y_target_processed', "
                        "or set loss.args.include_computed_diagnostics: false."
                    ),
                )

    if _get(conf, "loss", "args", "var_weighting", default="inverse_variance") in ("inverse_variance", "learnable"):
        if not _get(conf, "loss", "args", "scaler_path"):
            rep.error(
                "loss.args.scaler_path",
                "var_weighting needs per-variable variances from a fitted scaler, but scaler_path is unset.",
                fix="Set loss.args.scaler_path, or use var_weighting: none / manual.",
            )
    if _get(conf, "loss", "args", "use_latitude_weights", default=False) and not _get(
        conf, "loss", "args", "latitude_weights"
    ):
        rep.error(
            "loss.args.latitude_weights",
            "use_latitude_weights is true but no latitude_weights file is given.",
            fix="Set loss.args.latitude_weights to a dataset with a 'latitude' coordinate.",
        )

    # Univariate loss constraints: CRPS-family losses score an ensemble and are
    # rejected by BaseLoss at construction — except ring-crps, whose ensemble
    # lives across data-parallel ranks (its local score is elementwise).
    from credit.losses import is_crps_loss

    training_loss = _get(conf, "loss", "args", "training_loss", default="mse")
    if is_crps_loss(training_loss) and training_loss != "ring-crps":
        rep.error(
            "loss.args.training_loss",
            f"'{training_loss}' is an ensemble CRPS loss and cannot be used as a BaseLoss "
            "univariate per-variable loss (it needs an ensemble dimension in the tensor).",
            fix="Use an elementwise loss (mse, mae, huber, ...) or ring-crps (ensemble across dp ranks).",
        )
    elif training_loss == "ring-crps":
        if int(_get(conf, "trainer", "ensemble_size", default=1) or 1) <= 1:
            rep.error(
                "trainer.ensemble_size",
                "training_loss ring-crps uses one ensemble member per data-parallel rank and "
                "requires trainer.ensemble_size > 1 (it must equal the data-parallel world size "
                "at launch).",
                fix="Set trainer.ensemble_size to the number of data-parallel ranks.",
            )
        if not _get(conf, "loss", "args", "validation_loss"):
            rep.warn(
                "loss.args.validation_loss",
                "training_loss ring-crps with no validation_loss: validation keeps dp dataset "
                "sharding, so ranks hold different samples and the cross-rank spread term is "
                "meaningless.",
                fix="Set loss.args.validation_loss to a deterministic loss, e.g. mae.",
            )
    for var_key, spec in (_get(conf, "loss", "args", "base_loss_overrides", default={}) or {}).items():
        if is_crps_loss((spec or {}).get("loss")):
            rep.error(
                f"loss.args.base_loss_overrides.{var_key}",
                f"'{spec.get('loss')}' is a CRPS loss; CRPS losses are only supported as the "
                "training_loss itself (the trainer's ensemble setup keys off "
                "loss.args.training_loss and would not see the override).",
                fix="Use an elementwise loss in the override, or make ring-crps the training_loss.",
            )


def _check_trainer(conf: dict, rep: _Report) -> None:
    from credit.parallel.mesh import parse_parallelism_conf

    try:
        parse_parallelism_conf(conf)
    except (ValueError, KeyError) as exc:
        rep.error(
            "trainer.parallelism",
            str(exc),
            fix="parallelism:\n  data: fsdp2   # fsdp2 | ddp | none\n  tensor: 1\n  domain: 1",
        )

    if _get(conf, "trainer", "use_scheduler", default=False):
        sched = dict(_get(conf, "trainer", "scheduler", default={}) or {})
        stype = sched.pop("scheduler_type", None)
        builders = {
            "lambda": None,
            "plateau": ("torch.optim.lr_scheduler", "ReduceLROnPlateau"),
            "cosine-annealing": ("torch.optim.lr_scheduler", "CosineAnnealingLR"),
            "cosine-annealing-restarts": ("credit.scheduler", "CosineAnnealingWarmupRestarts"),
            "linear-warmup-cosine": ("credit.scheduler", "LinearWarmupCosineScheduler"),
            "warmup-stable-decay": ("credit.scheduler", "WarmupStableDecayScheduler"),
        }
        if stype not in builders:
            rep.error(
                "trainer.scheduler.scheduler_type",
                f"Unknown scheduler_type '{stype}'.{_suggest(stype, builders)}",
                fix=f"Valid: {', '.join(sorted(builders))}",
            )
        elif builders[stype] is not None:
            import importlib

            module_path, class_name = builders[stype]
            cls = getattr(importlib.import_module(module_path), class_name)
            # The optimizer is supplied positionally at build time; only the
            # config-provided keyword arguments are checked here.
            unknown = sorted(set(sched) - set(_accepted_params(cls)))
            if unknown:
                rep.error(
                    "trainer.scheduler",
                    f"'{stype}' does not accept {unknown}.",
                    fix=f"Accepted: {', '.join(p for p in _accepted_params(cls) if p != 'optimizer')}",
                )
            else:
                # Build it on a throwaway optimizer so value errors (missing arguments, bad orderings or
                # choices) are reported now rather than at job start.
                import torch

                dummy = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
                try:
                    cls(dummy, **sched)
                except (TypeError, ValueError, ZeroDivisionError) as exc:
                    rep.error("trainer.scheduler", f"'{stype}' cannot be built from these arguments: {exc}")

    grad_max_norm = _get(conf, "trainer", "grad_max_norm", default=0.0)
    if grad_max_norm == "dynamic":
        from credit.trainers.grad_clip import AdaptiveGradClipper

        clip_args = _get(conf, "trainer", "dynamic_grad_clip", default={}) or {}
        err = _bind_error(AdaptiveGradClipper, clip_args)
        if err is None:
            try:
                AdaptiveGradClipper(**clip_args)
            except ValueError as exc:
                err = str(exc)
        if err is not None:
            rep.error(
                "trainer.dynamic_grad_clip",
                err,
                fix="dynamic_grad_clip:\n  factor: 2.0\n  ema_decay: 0.99\n  warmup_steps: 50",
            )
    elif isinstance(grad_max_norm, str) or not (isinstance(grad_max_norm, (int, float)) and grad_max_norm >= 0):
        rep.error(
            "trainer.grad_max_norm",
            f"grad_max_norm must be 'dynamic' or a number >= 0 (0 disables clipping), got {grad_max_norm!r}.",
            fix="grad_max_norm: 'dynamic'   # or e.g. 1.0",
        )
    elif _get(conf, "trainer", "dynamic_grad_clip") is not None:
        rep.warn(
            "trainer.dynamic_grad_clip",
            f"dynamic_grad_clip is ignored because grad_max_norm is {grad_max_norm!r}, not 'dynamic'.",
        )

    ac = _get(conf, "trainer", "activation_checkpoint", default=False)
    if not isinstance(ac, bool) and not (isinstance(ac, list) and all(isinstance(n, str) for n in ac)):
        rep.error(
            "trainer.activation_checkpoint",
            f"Expected true/false or a list of block class names, got {ac!r}.",
            fix="activation_checkpoint: true          # blocks that opt in via _fsdp2_shard\n"
            "activation_checkpoint: [Transformer]  # or exact block class names",
        )
    if _get(conf, "trainer", "gradient_checkpointing") is not None:
        rep.warn(
            "trainer.gradient_checkpointing",
            "gradient_checkpointing is not read by the gen2 trainer; it is ignored.",
            fix="Use trainer.activation_checkpoint (true, or a list of exact block class names).",
        )

    if "sn_guard" in (conf.get("trainer") or {}):
        from credit.models.spectral_norm_guard import config_errors

        for message in config_errors(conf["trainer"]["sn_guard"]):
            rep.error(
                "trainer.sn_guard",
                message,
                fix="sn_guard: {enabled: true, min_norm: 0.5, reinit_iters: 20, warn_first: 3, warn_every: 100}\n"
                "# or sn_guard: false to turn the spectral-norm guard off",
            )

    epochs = _get(conf, "trainer", "epochs")
    num_epoch = _get(conf, "trainer", "num_epoch")
    if epochs is not None and num_epoch is not None and num_epoch > epochs:
        rep.warn(
            "trainer.num_epoch",
            f"num_epoch ({num_epoch}) exceeds epochs ({epochs}); `credit submit` chains jobs from "
            "their ratio and would submit a single job.",
        )

    num_checkpts = _get(conf, "trainer", "checkpoints_per_epoch", default=0) or 0
    if not isinstance(num_checkpts, int) or isinstance(num_checkpts, bool) or num_checkpts < 0:
        rep.error("trainer.checkpoints_per_epoch", f"Expected a non-negative integer, got {num_checkpts!r}.")
    elif num_checkpts > 0:
        from credit.trainers import _TRAINER_REGISTRY

        trainer_type = _get(conf, "trainer", "type")
        trainer_conf = conf.get("trainer") or {}
        # Unknown/custom types are left alone: a custom subclass of the gen2 trainer supports it.
        trainer_cls = (_TRAINER_REGISTRY.get(trainer_type) or (None, None))[1]
        if trainer_cls not in (None, "TrainerERA5Gen2"):
            rep.warn(
                "trainer.checkpoints_per_epoch",
                f"Mid-epoch checkpoints are gen2-only; trainer.type '{trainer_type}' ignores this setting and "
                "saves at the end of each epoch.",
            )
        elif "parallelism" not in trainer_conf and trainer_conf.get("mode") == "fsdp":
            rep.error(
                "trainer.checkpoints_per_epoch",
                "Not supported with legacy FSDP (trainer.mode: fsdp); training would refuse to start.",
                fix="trainer:\n  parallelism:\n    data: fsdp2\n# or: checkpoints_per_epoch: 0",
            )


def _check_paths(conf: dict, rep: _Report) -> None:
    """Existence checks for every file the config names."""
    save_loc = os.path.expandvars(conf.get("save_loc") or "")
    if save_loc:
        parent = os.path.dirname(save_loc.rstrip("/")) or "."
        if not os.path.isdir(save_loc) and not os.path.isdir(parent):
            rep.warn("save_loc", f"Neither {save_loc} nor its parent exists; training will try to create it.")
        if "$" in (conf.get("save_loc") or "") and "$" in save_loc:
            rep.warn(
                "save_loc",
                f"Unexpanded variable in save_loc after expansion: {save_loc}",
                fix="Check that the environment variable is set in the job script.",
            )

    seen = set()
    for where, path in _iter_config_paths(conf):
        expanded = os.path.expandvars(path)
        if expanded in seen:
            continue
        seen.add(expanded)
        if os.path.exists(expanded):
            continue
        if "scaler" in where:
            rep.info(
                where,
                f"Scaler file not found yet: {expanded}",
                fix="If you've just set up this config, run `credit preprocess -c <config>` to create it before training.",
            )
        else:
            rep.error(where, f"File not found: {expanded}")

    # level_info_file resolves against credit/metadata when given as a bare name.
    from credit.metadata import get_meta_file_path

    for section in ("per_step", "post_rollout"):
        for name, block in (_get(conf, "postblocks", section, default={}) or {}).items():
            if not isinstance(block, dict):
                continue
            meta_file = (block.get("args") or {}).get("level_info_file")
            if meta_file and not os.path.exists(get_meta_file_path(meta_file)):
                rep.error(
                    f"postblocks.{section}.{name}.level_info_file",
                    f"Metadata file not found: {meta_file} (resolved to {get_meta_file_path(meta_file)})",
                )


def _check_scaler_stats(conf: dict, rep: _Report) -> None:
    """Flag fitted scaler channels whose statistics make the transform NaN or inf.

    A channel that was all-NaN or constant when ``credit preprocess`` fit it
    (e.g. ARCO ERA5 cloud cover on the top hybrid levels) stores a NaN mean or a
    zero variance/range. Scaling divides by it, so every sample comes out
    NaN/inf and the first loss is NaN. Only files that already exist are read.
    """
    import torch

    seen = set()
    for where, path in _iter_config_paths(conf):
        expanded = os.path.expandvars(path)
        if "scaler" not in where or expanded in seen or not os.path.isfile(expanded):
            continue
        seen.add(expanded)
        try:
            from bridgescaler import load_scaler_dict

            scaler_dict = load_scaler_dict(expanded)
        except Exception as exc:  # noqa: BLE001
            rep.warn(where, f"Could not read scaler {expanded}: {type(exc).__name__}: {exc}")
            continue
        for keys, scaler in _iter_scalers(scaler_dict):
            data_type, var_key = "/".join(keys[:-1]) or "-", keys[-1]
            stats = {name: getattr(scaler, name, None) for name in ("mean_x_", "var_x_", "min_x_", "max_x_")}
            stats = {k: torch.as_tensor(v).double().flatten() for k, v in stats.items() if v is not None}
            if not stats:
                continue
            bad = torch.zeros_like(next(iter(stats.values())), dtype=torch.bool)
            for value in stats.values():
                bad |= ~torch.isfinite(value)
            if "var_x_" in stats:
                bad |= stats["var_x_"] <= 0
            if "min_x_" in stats and "max_x_" in stats:
                bad |= stats["max_x_"] <= stats["min_x_"]
            if bad.any():
                channels = (bad.nonzero().flatten() + 1).tolist()
                shown = ", ".join(map(str, channels[:10])) + (" ..." if len(channels) > 10 else "")
                rep.error(
                    where,
                    f"Scaler {expanded} [{data_type}] {var_key}: {len(channels)} channel(s) have a "
                    f"NaN/inf statistic or zero variance (1-based channel/level: {shown}). Scaling "
                    "them produces NaN/inf, so training fails on the first batch.",
                    fix="Drop those levels, or fill their NaNs with a fill_values preblock before the "
                    "scaler and give the now-constant channels a finite mean and a nonzero variance "
                    "in the scaler JSON (e.g. the nearest valid level's variance).",
                )


def _check_transformed_variance_weights(conf: dict, rep: _Report) -> None:
    """Warn where a log- or sqrt-transformed variable's inverse-variance weight is unreliable.

    Covers variables an ``exp_transform`` or ``square_transform`` postblock returns
    to physical units in ``y_processed`` (``credit.losses.base.UNIT_TRANSFORMS``).

    The scaler of a log-transformed variable holds its log-space mean ``m`` and
    variance ``s2``; BaseLoss and the gen2 metrics turn them into a physical
    variance with the first-order estimate ``exp(2m) * s2``
    (``credit.losses.base._physical_variance_from_log``). With a small ``s2`` any
    reasonable estimate agrees, but the lognormal moment exceeds the first-order
    one by ``(exp(s2) - 1) * exp(s2) / s2`` (4.7x at ``s2 = 1``, 24x at 2). A
    spread that wide means the variable's real physical variance, and so its
    weight, is not pinned down by the scaler. Zero-inflated fields (precipitation,
    cloud water) are the worst case: there the first-order estimate can be orders
    of magnitude too small, so the variable dominates the loss. Variables with exact
    physical-unit statistics in the scaler's ``*_physical.json`` sidecar (written
    by ``credit preprocess``) are weighted by those instead and are not flagged.

    A sqrt-transformed variable without sidecar statistics is always flagged: its
    physical variance is estimated as ``4 m^2 s2 + 2 s2^2`` from the sqrt-space
    mean and variance (``_physical_variance_from_sqrt``), which is exact only when
    the sqrt-space values are normal. The second term dominating (``s2 > 2 m^2``)
    marks a zero-inflated field, where the estimate is least reliable.
    """
    import math

    import torch

    from credit.losses.base import (
        UNIT_TRANSFORMS,
        _load_physical_scalers,
        _matching_unit_spec,
        _physical_variance_from_log,
        _physical_variance_from_sqrt,
        _scaler_channel_variance,
        unit_transform_specs,
    )

    specs = unit_transform_specs(conf)
    if not specs:
        return
    sections = {}  # scaler path -> sections that weight by it
    for top in ("loss", "metrics"):
        if top == "loss" and _get(conf, "loss", "type") != "base":
            continue
        if _get(conf, top, "args", "var_weighting", default="inverse_variance") not in (
            "inverse_variance",
            "learnable",
        ):
            continue
        path = _get(conf, top, "args", "scaler_path")
        if isinstance(path, str) and os.path.isfile(os.path.expandvars(path)):
            sections.setdefault(os.path.expandvars(path), []).append(top)

    for path, tops in sections.items():
        try:
            from bridgescaler import load_scaler_dict

            target = load_scaler_dict(path)["target"]
        except Exception as exc:  # noqa: BLE001
            rep.warn(f"{tops[0]}.args.scaler_path", f"Could not read scaler {path}: {type(exc).__name__}: {exc}")
            continue
        try:
            physical = _load_physical_scalers(path)
        except Exception as exc:  # noqa: BLE001
            rep.warn(
                f"{tops[0]}.args.scaler_path",
                f"Could not read the physical-unit stats next to {path}: {type(exc).__name__}: {exc}",
            )
            physical = {}
        where = f"{tops[0]}.args.var_weighting"
        users = " and ".join(tops)
        refit = (
            "Re-run `credit preprocess` (move the existing scaler aside first) to record exact physical-unit statistics"
        )
        for source_scalers in target.values():
            for var_key, scaler in source_scalers.items():
                spec = _matching_unit_spec(var_key, specs)
                var = _scaler_channel_variance(scaler)
                if spec is None or var is None or not torch.isfinite(var).all() or var_key in physical:
                    continue
                space = UNIT_TRANSFORMS[spec["type"]]["space"]
                mean = getattr(scaler, "mean_x_", None)
                if mean is None:
                    rep.warn(
                        where,
                        f"'{var_key}' is {spec['type']}ed back to physical units, but its scaler has no mean "
                        f"to convert the {space}-space variance, so the {users} weight it with the {space}-space "
                        "variance (orders of magnitude off).",
                        fix=(
                            f"{refit}, or set\n"
                            f"variable_weights:\n  {var_key}: <1 / physical variance>   # or var_weighting: manual"
                        ),
                    )
                    continue
                mean = torch.as_tensor(mean, dtype=torch.float64).flatten()
                if spec["type"] == "square_transform":
                    estimate = _physical_variance_from_sqrt(mean, var)
                    zero_inflated = bool((var.double() > 2 * mean**2).any())
                    rep.warn(
                        where,
                        f"'{var_key}' is square_transformed back to physical units, but the scaler has no "
                        f"physical-unit statistics for it, so its {users} weight uses a variance estimated "
                        f"from the sqrt-space mean and variance ({float(estimate.mean()):.3g}, exact only if "
                        "the sqrt-space values are normal)."
                        + (
                            " Its sqrt-space spread is large relative to its mean (a zero-inflated or strongly "
                            "skewed field), where that estimate is least reliable."
                            if zero_inflated
                            else ""
                        ),
                        fix=(
                            f"{refit}, or measure the variable's physical-unit variance V (level mean) and set\n"
                            f"variable_weights:\n  {var_key}: {float(estimate.mean()):.3g} / V"
                        ),
                    )
                    continue
                s2 = var.double() * {"e": 1.0, "2": math.log(2.0), "10": math.log(10.0)}[spec["base"]] ** 2
                first_order = _physical_variance_from_log(mean, var, spec["base"], spec["eps"])
                lognormal = torch.expm1(s2) * torch.exp(s2) * first_order / s2.clamp_min(1e-300)
                # The weight uses the level mean, so compare the estimators where it counts.
                spread = float(lognormal.mean() / first_order.mean())
                if math.isnan(spread) or spread < _LOG_VARIANCE_SPREAD_WARN:  # nan: all-zero variance
                    continue
                rep.warn(
                    where,
                    f"'{var_key}' is weighted in physical units from log-space scaler statistics with a "
                    f"large spread (log variance up to {float(s2.max()):.2g}). The first-order variance "
                    f"used for its {users} weight ({float(first_order.mean()):.3g}) and the lognormal "
                    f"moment differ by {spread:.3g}x, so the weight is uncertain by at least that much; "
                    "for zero-inflated fields the first-order estimate can be far too small.",
                    fix=(
                        f"{refit}, or measure the variable's physical-unit variance V (level mean) and set\n"
                        f"variable_weights:\n  {var_key}: {float(first_order.mean()):.3g} / V"
                    ),
                )


def _iter_scalers(tree, keys=()):
    """Yield ``(key_path, scaler)`` for every fitted scaler in a ``load_scaler_dict`` tree.

    Scaler files nest ``{data_type: {source: {var: scaler}}}`` or, for a single
    data type, ``{source: {var: scaler}}``; walking recursively handles both.
    """
    if isinstance(tree, dict):
        for key, value in tree.items():
            yield from _iter_scalers(value, (*keys, str(key)))
    elif tree is not None and keys:
        yield keys, tree


def _iter_config_paths(conf: dict):
    """Yield ``(where, path)`` for the file-valued settings worth existence-checking."""
    for section in ("preblocks", "postblocks"):
        for phase, blocks in (conf.get(section) or {}).items():
            for name, block in (blocks or {}).items():
                if not isinstance(block, dict):
                    continue
                for key in ("scaler_path", "latitude_weights"):
                    value = (block.get("args") or {}).get(key)
                    if isinstance(value, str) and value:
                        yield f"{section}.{phase}.{name}.{key}", value
    for key in ("scaler_path", "latitude_weights"):
        for top in ("loss", "metrics"):
            value = _get(conf, top, "args", key)
            if isinstance(value, str) and value:
                yield f"{top}.args.{key}", value
    value = _get(conf, "model", "scrip_path")
    if isinstance(value, str) and value:
        yield "model.scrip_path", value


def _check_channel_schema(conf: dict, rep: _Report) -> None:
    """Derive the channel schema, and compare it with any saved one."""
    from credit.datasets.gen_2.channel_utils import DEFAULT_SCHEMA_FILENAME, ChannelSchema

    try:
        schema = ChannelSchema.from_config(conf)
    except (KeyError, ValueError) as exc:
        rep.error(
            "data.source",
            f"Channel schema cannot be derived from this config: {exc}",
            fix="Set data.source.<name>.levels or model.levels.",
        )
        return

    saved_path = os.path.join(os.path.expandvars(conf.get("save_loc") or ""), DEFAULT_SCHEMA_FILENAME)
    if not os.path.isfile(saved_path):
        return
    try:
        saved = ChannelSchema.load(saved_path)
    except Exception as exc:  # noqa: BLE001
        rep.warn("save_loc", f"Could not read the saved channel schema {saved_path}: {exc}")
        return
    if saved.input_layout != schema.input_layout or saved.target_layout != schema.target_layout:
        rep.error(
            "save_loc",
            f"The channel schema saved at {saved_path} disagrees with this config. Training loads the "
            "SAVED schema, so your config edits will not take effect and may corrupt reconstruction.",
            fix="Delete the saved schema to re-derive it, or train into a fresh save_loc.",
        )


def _check_deep_loads(conf: dict, rep: _Report) -> None:
    """Actually construct the loss and metrics (blocks/model handled in place)."""
    from credit.losses import load_loss
    from credit.metrics import load_metric

    skipped = False
    for label, fn in (("loss", load_loss), ("metrics", load_metric)):
        pending = _awaits_preprocess(_get(conf, label, "args", default={}))
        if pending:
            skipped = True
            continue
        try:
            fn(conf)
        except Exception as exc:  # noqa: BLE001
            rep.error(label, f"Failed to load: {type(exc).__name__}: {exc}")
    if skipped:
        rep.info(
            "--deep",
            "Skipped constructing everything that reads a scaler that has not been fitted yet; "
            "re-run --deep after `credit preprocess` to check those too.",
        )


def _check_account(conf: dict, pbs: dict, rep: _Report) -> None:
    """Report which account `credit submit` will charge, or that none resolves."""
    # Perlmutter blocks (written by `credit begin` under pbs:) carry SLURM-only keys.
    slurm = "slurm" in conf or any(k in pbs for k in ("constraint", "qos", "partition"))
    env_var = "SLURM_ACCOUNT" if slurm else "PBS_ACCOUNT"
    env_account = _nonblank(os.environ.get(env_var))
    account = _nonblank(pbs.get("project")) or _nonblank(pbs.get("account"))
    if account:
        if env_account and env_account != account:
            rep.info(
                "pbs.project",
                f"'{account}' overrides ${env_var} ({env_account}); `credit submit` will charge '{account}'.",
                fix=f"Delete pbs.project to charge ${env_var} instead.",
            )
    elif env_account:
        rep.info("pbs.project", f"Unset; `credit submit` will charge ${env_var} ({env_account}).")
    elif slurm:
        rep.info(
            "pbs.project",
            "No SLURM account; jobs will charge your default allocation.",
            fix="project: <YOUR_ACCOUNT>   # or export SLURM_ACCOUNT",
        )
    else:
        rep.warn(
            "pbs.project",
            "No PBS account: `credit submit` will fail unless you pass --account or export PBS_ACCOUNT.",
            fix="project: <YOUR_ACCOUNT>   # or export PBS_ACCOUNT",
        )


def _check_pbs(conf: dict, rep: _Report) -> None:
    pbs = conf.get("pbs") or {}
    if not pbs:
        # A SLURM-only config (`slurm:` block, no `pbs:`) still needs its account reported;
        # the queue/gpu_type checks below are PBS-specific.
        if conf.get("slurm"):
            _check_account(conf, conf["slurm"], rep)
        elif not _nonblank(os.environ.get("PBS_ACCOUNT")):
            # INFO, not WARN: a laptop/workstation config has no pbs: block and never submits.
            rep.info(
                "pbs.project",
                "No pbs: block and $PBS_ACCOUNT is unset; `credit submit` will need --account.",
                fix="export PBS_ACCOUNT=<YOUR_ACCOUNT>   # or add pbs: {project: <YOUR_ACCOUNT>}",
            )
        return
    # gpu_type is only used by the Casper template; leaving it unset requests any
    # NVIDIA GPGPU, which is a valid (and usually faster-queuing) choice.
    if pbs.get("queue") in ("casper", "gpgpu") and "gpu_type" not in pbs:
        rep.info(
            "pbs.gpu_type",
            "Unset; Casper jobs will run on any available NVIDIA GPGPU. "
            "Set gpu_type (a100_80gb, h100, v100, ...) to pin a specific model.",
        )
    # The config names a queue but not a cluster, so the queue is what says which
    # machine this block was written for.  Say so — reusing a Derecho block on
    # Casper (or vice versa) is rejected by `credit submit`.
    queue = pbs.get("queue")
    targets = []
    if queue:
        name = str(queue).split("@", 1)[0].strip().lower()
        targets = sorted(c for c, queues in _PBS_QUEUES.items() if name in queues)
        if not targets:
            rep.warn(
                "pbs.queue",
                f"'{name}' is not a known Casper or Derecho queue.",
                fix="queue: casper   # or 'main' on Derecho",
            )
        elif len(targets) == 1:
            rep.info(
                "pbs.queue",
                f"'{name}' is a {targets[0].capitalize()} queue; "
                f"`credit submit --cluster {targets[0]}` is the matching target.",
            )
    _check_account(conf, pbs, rep)
    for key in ("job_name", "walltime", "queue"):
        if key not in pbs:
            rep.warn(f"pbs.{key}", f"'{key}' is unset; `credit submit` will fall back to a built-in default.")
    if len(targets) == 1:
        _check_pbs_memory(conf, pbs, targets[0], rep)
    else:
        _report_pbs_memory_unknown_cluster(conf, pbs, rep)


def _mem_gb(value) -> float | None:
    """A PBS memory string ("480GB", "1tb", "512mb") in GB, or None if it does not parse."""
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([kmgt]?)b?\s*", str(value).lower())
    if not match:
        return None
    return float(match.group(1)) * {"k": 2.0**-20, "m": 2.0**-10, "g": 1.0, "t": 1024.0, "": 2.0**-30}[match.group(2)]


def _pbs_gpus(pbs: dict, cluster: str) -> int:
    return int(pbs.get("ngpus") or pbs.get("gpus") or _PBS_DEFAULTS[cluster]["gpus"])


def _check_pbs_memory(conf: dict, pbs: dict, cluster: str, rep: _Report) -> None:
    """Compare the config-derived memory estimate (``auto_mem``, float32 data) with ``pbs.mem``.

    ``pbs.mem: auto`` reports what ``credit submit`` will request; a numeric (or
    unset, i.e. the built-in default) request below the training estimate, or an
    estimate that exceeds one node, is a warning. The GPU count is ``pbs.ngpus``;
    ``credit submit --gpus`` can change it, and the estimate scales with it.
    """
    gpus = _pbs_gpus(pbs, cluster)
    gpu_type = pbs.get("gpu_type")
    train = auto_mem(conf, cluster, gpus, gpu_type)
    if train is None:
        return
    preprocess = auto_mem(conf, cluster, gpus, gpu_type, include_validation=False)
    gpu_note = f"for {gpus} GPU(s) per node (pbs.ngpus; `credit submit --gpus` changes it)"
    mem = pbs.get("mem")
    if str(mem).strip().lower() == "auto":
        rep.info(
            "pbs.mem",
            f"auto: `credit submit` will request {train.mem} per node for training {gpu_note} "
            f"({train.explanation}) and {preprocess.mem} for preprocessing (training DataLoader only).",
        )
    elif not train.exceeds_node:  # a capped estimate gets the warning below instead
        requested = mem if mem is not None else site_default_mem(cluster, gpus, gpu_type)
        requested_gb = _mem_gb(requested)
        if requested_gb is not None and requested_gb < train.need_gb:
            shown = (
                f"pbs.mem {mem}"
                if mem is not None
                else f"pbs.mem is unset, so `credit submit` requests {requested}, which"
            )
            rep.warn(
                "pbs.mem",
                f"{shown} is below the estimated {train.need_gb:.0f} GB per node for training {gpu_note} "
                f"({train.explanation}). The job may run out of host memory.",
                fix=f"mem: auto   # requests {train.mem}",
            )
    if train.exceeds_node:
        rep.warn(
            "pbs.mem",
            f"The estimated memory is more than one {cluster} node offers {gpu_note} ({train.explanation}).",
            fix="Reduce train_batch_size / valid_batch_size, thread_workers / valid_thread_workers or "
            "prefetch_factor, or use fewer levels"
            + (", or set pbs.gpu_type to a larger node type." if cluster == "casper" else "."),
        )


def _report_pbs_memory_unknown_cluster(conf: dict, pbs: dict, rep: _Report) -> None:
    """Report the memory estimate when ``pbs.queue`` does not name a single cluster.

    The node cap and site default depend on the cluster, so show what
    ``credit submit`` would request on each; the estimate itself does not.
    """
    requests = {}
    for cluster in sorted(_PBS_QUEUES):
        estimate = auto_mem(conf, cluster, _pbs_gpus(pbs, cluster), pbs.get("gpu_type"))
        if estimate is None:
            return
        requests[cluster] = estimate
    first = next(iter(requests.values()))
    per_cluster = ", ".join(f"{e.mem} on {c.capitalize()}" for c, e in requests.items())
    if str(pbs.get("mem")).strip().lower() == "auto":
        message = f"auto: the cluster depends on `credit submit --cluster`; training would request {per_cluster}"
    else:
        message = (
            f"pbs.queue does not name one cluster, so pbs.mem was not compared; `mem: auto` would request {per_cluster}"
        )
    rep.info("pbs.mem", f"{message} (the config needs an estimated {first.need_gb:.0f} GB per node).")


def _check_torchrun_args(conf: dict, rep: _Report) -> None:
    for block in ("pbs", "slurm"):
        sched = conf.get(block) or {}
        if "torchrun_args" not in sched:
            continue
        err = torchrun_args_error(sched["torchrun_args"])
        if err:
            rep.error(f"{block}.torchrun_args", err, fix='torchrun_args: "--numa-binding=node"')
    pbs = conf.get("pbs") or {}
    # Casper jobs are always single-node, so nodes > 1 means a Derecho block.
    if pbs.get("torchrun_args") and int(pbs.get("nodes") or 1) > 1:
        rep.warn(
            "pbs.torchrun_args",
            "Multi-node Derecho jobs launch with mpiexec by default, which runs python directly "
            "and ignores torchrun_args.",
            fix="credit submit --cluster derecho --launcher pbsdsh ...",
        )


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _run_checks(conf: dict, rep: _Report, deep: bool = False, config_path: str | None = None) -> None:
    """Run every check on *conf*. Given *config_path*, relative paths in *conf* are first resolved in place
    (and warned about), so the existence checks look where the job will."""
    _check_top_level(conf, rep)
    if _detect_generation(conf, rep) == "gen1":
        return
    if config_path is not None:
        for where, original, resolved in resolve_config_paths(conf, config_path):
            rep.warn(
                where,
                f"Relative path '{original}' resolves against the config's directory: {resolved}",
                fix="Use an absolute or $VAR-based path to make it explicit.",
            )

    # Custom classes registered by the config must be importable before any
    # registry lookup, or a valid custom type looks like a typo.
    try:
        from credit.registry import load_custom_objects

        load_custom_objects(conf)
    except Exception as exc:  # noqa: BLE001
        rep.error("custom_objects", f"Failed to load: {type(exc).__name__}: {exc}")

    # A data-only fragment has nothing to say about models, losses, or training.
    checks = [_check_data_sources, _check_validation_data, _check_paths, _check_scaler_stats]
    if not _is_data_fragment(conf):
        checks += [
            _check_registry_keys,
            _check_channel_counts,
            _check_model_geometry,
            _check_padding_conf,
            _check_loss_pipeline,
            _check_plot_denorm_ready,
            _check_transformed_variance_weights,
            _check_trainer,
            _check_channel_schema,
            _check_pbs,
            _check_torchrun_args,
        ]
    for check in checks:
        try:
            check(conf, rep)
        except Exception as exc:  # noqa: BLE001 — a crashing check must not hide the others
            rep.warn(check.__name__, f"Check itself failed: {type(exc).__name__}: {exc}")

    block_checks = [_check_blocks] if _is_data_fragment(conf) else [_check_blocks, _check_model]
    for check in block_checks:
        try:
            check(conf, rep, deep)
        except Exception as exc:  # noqa: BLE001
            rep.warn(check.__name__, f"Check itself failed: {type(exc).__name__}: {exc}")

    if deep:
        try:
            _check_deep_loads(conf, rep)
        except Exception as exc:  # noqa: BLE001
            rep.warn("_check_deep_loads", f"Check itself failed: {type(exc).__name__}: {exc}")


def _check(args: argparse.Namespace) -> None:
    # --json output must stay parseable, so the progress line goes to stderr there.
    stream = sys.stderr if getattr(args, "json", False) else sys.stdout
    print(f"Checking config: {args.config} ...", file=stream, flush=True)
    rep = _Report(args.config)
    conf = _load_config(args.config, rep)
    if conf is not None:
        _run_checks(conf, rep, deep=getattr(args, "deep", False), config_path=args.config)
    if getattr(args, "json", False):
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        rep.render()
    sys.exit(rep.exit_code(strict=getattr(args, "strict", False)))

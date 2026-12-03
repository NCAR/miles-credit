import torch
from bridgescaler import load_scaler_dict, scale_var_dict
from bridgescaler.distributed_tensor import DStandardScalerTensor, DQuantileScalerTensor, DMinMaxScalerTensor
from credit.preblock.base import BasePreblock
from os.path import exists, expandvars, splitext
from os import makedirs
from ._utils import (
    _parse_variable_selection,
    _flatten_spatial_tensors,
    _unflatten_spatial_tensors,
    _any_mps,
    _to_cpu,
)

_SCALER_REGISTRY = {
    "standard": DStandardScalerTensor,
    "quantile": DQuantileScalerTensor,
    "minmax": DMinMaxScalerTensor,
}


def physical_stats_path(scaler_path: str) -> str:
    """Sidecar file holding physical-unit target statistics for a scaler file.

    ``credit preprocess`` writes it next to ``scaler_path`` (``scaler.json`` ->
    ``scaler_physical.json``) when log- or sqrt-transformed target variables are
    scaled there: a standard scaler fit on their values *before* the
    ``log_transform`` / ``sqrt_transform`` preblock (any preblock with
    ``changes_units = True``), so the loss and metrics can weight them by their exact
    physical-unit variance (see ``credit.losses.base._load_target_variances``).
    """
    root, ext = splitext(expandvars(scaler_path))
    return f"{root}_physical{ext or '.json'}"


def fit_physical_target_stats(
    unit_block, batch: dict, accumulated: dict | None = None, spatial_variables: list | None = None
) -> dict | None:
    """Fit standard scalers on the target variables a unit-changing preblock transforms.

    ``unit_block`` is a preblock with ``changes_units = True`` (``LogTransform``,
    ``SqrtTransform``); ``batch`` is the batch as it reaches it (still in physical
    units). ``spatial_variables`` are the full keys a scaler preblock scales per
    grid point; those are fit per grid point here too, so their level-mean variance
    is the mean of each point's variance over time, as for their transformed-space
    scaler, rather than a variance pooled over the whole map.
    Returns ``{"target": {source: {var_key: scaler}}}`` merged into ``accumulated``,
    or ``accumulated`` unchanged when the block transforms no target variables.
    """
    if "target" not in unit_block.data_types or "target" not in batch:
        return accumulated
    variables = _parse_variable_selection(unit_block.variables, batch, ["target"])
    fit_batch, _ = _flatten_spatial_tensors({"target": batch["target"]}, spatial_variables or [])
    if _any_mps(fit_batch):
        # bridgescaler accumulates stats in float64, which MPS (e.g., on macOS system)
        # doesn't support, so move to CPU. For more details see issue #548.
        fit_batch = _to_cpu(fit_batch)
    fitted = scale_var_dict(fit_batch, DStandardScalerTensor(channels_last=False), "fit", variables)
    fitted = {"target": {src: v for src, v in fitted.get("target", {}).items() if v}}
    if not fitted["target"]:
        return accumulated
    return fitted if accumulated is None else _combine_scaler_dicts(accumulated, fitted)


def _move_leaf_scaler_to_cpu(scaler):
    """Move all tensor attributes of a single fitted scaler object to CPU in-place."""
    for attr, val in vars(scaler).items():
        if torch.is_tensor(val):
            setattr(scaler, attr, val.cpu())
        elif isinstance(val, dict):
            for k, v in val.items():
                if torch.is_tensor(v):
                    val[k] = v.cpu()
    return scaler


def move_scaler_dict_to_cpu(scaler_dict):
    """Recursively move all tensor statistics in a nested scaler dict to CPU.

    Required before ``gather_object`` in multi-GPU runs: each rank's scaler
    holds tensors on its own device, and combining scalers from different
    devices raises a device-mismatch error.
    """
    if isinstance(scaler_dict, dict):
        return {k: move_scaler_dict_to_cpu(v) for k, v in scaler_dict.items()}
    return _move_leaf_scaler_to_cpu(scaler_dict)


def _combine_scaler_dicts(a, b):
    """Recursively merge two nested scaler dicts by summing matching leaf scalers.

    bridgescaler distributed scalers implement ``__add__`` as a running merge of
    fitted statistics, so summing per-batch (or per-rank) fits yields the combined
    fit over all the underlying data.
    """
    if isinstance(a, dict):
        return {k: _combine_scaler_dicts(a[k], b[k]) for k in a}
    return a + b


def combine_scaler_dicts(scaler_dicts):
    """Combine a list of nested scaler dicts into a single merged scaler dict.

    Args:
        scaler_dicts (list): Nested scaler dicts with identical structure, e.g. the
            per-rank results gathered in ``credit.applications.preprocess``.

    Returns:
        dict: A single nested scaler dict merging the statistics of every input.
    """
    combined = scaler_dicts[0]
    for scaler_dict in scaler_dicts[1:]:
        combined = _combine_scaler_dicts(combined, scaler_dict)
    return combined


def _standard_scaler_from_stats(mean, std, channels_last: bool = False) -> DStandardScalerTensor:
    """A fitted standard scaler with one column per value of *mean* / *std* (flattened).

    The variance is squared in float64, then stored in float32 like a fitted scaler's.
    ``n_`` is set to 1 per column: it only weights a later refit, which a scaler built
    from someone else's statistics has no sample count for anyway.
    """
    import numpy as np

    mean64 = np.asarray(mean, dtype=np.float64).reshape(-1)
    std64 = np.asarray(std, dtype=np.float64).reshape(-1)
    sc = DStandardScalerTensor(channels_last=channels_last)
    sc.mean_x_ = torch.tensor(mean64.astype(np.float32))
    sc.var_x_ = torch.tensor((std64**2).astype(np.float32))
    sc.x_columns_ = list(range(mean64.size))
    sc.n_ = torch.ones(mean64.size, dtype=torch.float32)
    sc._fit = True
    return sc


def _stats_for_variable(conf, var_key, n_levels, spatial, mean_ds, std_ds, mean_path):
    """Return ``(mean, std)`` arrays for *var_key* from gen1-style mean/std datasets, shaped for its scaler."""
    import numpy as np

    source, _, dim, name = var_key.split("/", 3)
    if name not in mean_ds.data_vars or name not in std_ds.data_vars:
        raise KeyError(
            f"'{name}' (for {var_key}) is not in both statistics files ({mean_path} and its std file). "
            "Narrow the scaler block's `variables` to the variables the files cover."
        )
    mean, std = mean_ds[name], std_ds[name]
    if mean.shape != std.shape:
        raise ValueError(f"'{name}' has shape {mean.shape} in the mean file but {std.shape} in the std file.")

    if spatial:
        # Per-gridpoint statistics: one column per point, in the same row-major order
        # the scaler block flattens the field in. The grid size is checked on the first batch.
        if mean.size == 1:
            raise ValueError(f"{var_key} is in `spatial_variables`, but its statistics are a single value.")
    elif dim == "3d":
        if mean.size != n_levels:
            src_conf = conf["data"]["source"][source]
            level_coord, levels = src_conf.get("level_coord", "level"), src_conf.get("levels")
            if levels and level_coord in mean.dims:
                mean, std = mean.sel({level_coord: levels}), std.sel({level_coord: levels})
            if mean.size != n_levels:
                raise ValueError(
                    f"'{name}' has {mean.size} values in the statistics files, but {var_key} has {n_levels} "
                    f"levels. Set data.source.{source}.levels to values of the files' '{level_coord}' "
                    "coordinate so the matching levels can be selected."
                )
    elif mean.size != 1:
        raise ValueError(
            f"'{name}' has {mean.size} values in the statistics files, but {var_key} is scaled with one "
            "mean/std. If they are per-gridpoint statistics, add the variable to the block's `spatial_variables`."
        )

    mean, std = np.asarray(mean.values, dtype=np.float64), np.asarray(std.values, dtype=np.float64)
    if not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all()):
        raise ValueError(f"'{name}' has a non-finite mean or a std that is not positive in the statistics files.")
    return mean, std


def scaler_dict_from_stats(conf: dict, block: "BridgeScalerTransform", mean_path: str, std_path: str) -> dict:
    """Build the scaler dict *block* would load, from gen1-style mean/std NetCDF files instead of a fit.

    This is what ``credit preprocess --from-stats`` writes to the block's ``scaler_path``.
    Variable keys come from the config's channel schema, filtered by the block's
    ``variables`` and ``data_types``, exactly as the block would select them from a batch.
    Each NetCDF variable is matched by short name (the last part of the key). Its values
    are used as they are: one per level for a 3-D variable (selecting the source's
    ``levels`` from the files' ``level_coord`` when the files have more), one for a 2-D
    variable, and one per gridpoint for a variable in ``spatial_variables``.

    Args:
        conf: the full config dict.
        block: the ``BridgeScalerTransform`` preblock to build the scaler for.
        mean_path: NetCDF file of per-variable means.
        std_path: NetCDF file of per-variable standard deviations.

    Returns:
        dict: ``{data_type: {source: {var_key: scaler}}}``, the layout ``save_scaler_dict`` writes.
    """
    import xarray as xr

    from credit.datasets.gen_2.channel_utils import ChannelSchema

    schema = ChannelSchema.from_config(conf)
    layouts = {"input": schema.input_layout, "target": schema.target_layout}
    data_types = list(block.data_types) if block.data_types is not None else ["input", "target"]

    # A key-only stand-in for a batch, so the block's (partial) variable names expand as they would on data.
    skeleton = {dt: {} for dt in data_types}
    n_levels = {}
    for dt in data_types:
        for entry in layouts[dt]:
            skeleton[dt].setdefault(entry["var_key"].split("/")[0], {})[entry["var_key"]] = None
            n_levels[entry["var_key"]] = entry["n_levels"]
    variables = _parse_variable_selection(block.variables, skeleton, data_types)
    spatial = set(
        _parse_variable_selection(block.spatial_variables, skeleton, data_types) if block.spatial_variables else []
    )
    if not variables:
        raise ValueError(f"The scaler block's variables {block.variables} match no variable in the config's schema.")
    if spatial - set(variables):
        raise ValueError(
            f"spatial_variables must also be selected by `variables` (missing: {spatial - set(variables)})."
        )

    channels_last = bool(block.scaler_params.get("channels_last", False))
    scalers = {}
    with xr.open_dataset(mean_path) as mean_ds, xr.open_dataset(std_path) as std_ds:
        for var_key in variables:
            mean, std = _stats_for_variable(
                conf, var_key, n_levels[var_key], var_key in spatial, mean_ds, std_ds, mean_path
            )
            scalers[var_key] = _standard_scaler_from_stats(mean, std, channels_last)

    # A variable that is both input and target shares one scaler, as in a fitted file.
    return {
        dt: {
            source: {key: scalers[key] for key in keys if key in scalers}
            for source, keys in skeleton[dt].items()
            if any(key in scalers for key in keys)
        }
        for dt in data_types
    }


class BridgeScalerTransform(BasePreblock):
    """Scaling preblock using a dictionary of bridgescaler scalers to fit and transform CREDIT state dictionaries.

    Applies per-variable z-score scaling (or its inverse) to tensors in a
    nested batch dict of the form ``batch[data_type][source][var_key]``.

    The scaler dict mirrors the batch structure — it is organized as
    ``{data_type: {source: {var_key: scaler}}}``. Variables that only exist in
    one data type (e.g. statics and dynamic forcings are ``"input"`` only) are
    therefore only scaled in that data type; no special configuration is needed.
    The scaler dict is produced by running ``credit preprocess``.

    ``variables`` accepts full variable keys (e.g. ``"era5/prognostic/3d/T"``),
    partial paths (e.g. ``"era5/prognostic"`` — expands to all variables whose
    key starts with that prefix), or an empty list (expands to all variables).
    The expansion is resolved lazily against the actual batch on the first
    forward call.

    ``data_types`` scopes which data types this scaler instance processes. Its
    main use case is multi-step rollout training, where the input is already
    scaled from the previous step and only the target needs to be scaled. Omit
    it (or pass ``["input", "target"]``) to scale both sides as usual.

    Config examples::

        # Scale specific variables in both input and target (default behaviour)
        type: "bridgescaler_transform"
        args:
            scaler_path: "/path/to/scaler.json"
            variables:
                - "era5/prognostic/3d/T"
                - "era5/prognostic/3d/U"
            method: "transform"

        # Scale all variables (input and target) by leaving variables empty
        type: "bridgescaler_transform"
        args:
            scaler_path: "/path/to/scaler.json"
            variables: []
            method: "transform"

        # Scale all prognostic variables using a partial path
        type: "bridgescaler_transform"
        args:
            scaler_path: "/path/to/scaler.json"
            variables:
                - "era5/prognostic"
            method: "transform"

        # Multi-step rollout: scale only the target (input already scaled)
        type: "bridgescaler_transform"
        args:
            scaler_path: "/path/to/scaler.json"
            variables: []
            method: "transform"
            data_types:
                - "target"

        # Grid-wise scaling: variables in `spatial_variables` are scaled per
        # gridpoint (one mean/variance per lat/lon cell) rather than per level.
        # Their scaler's x_columns_/mean_x_/var_x_ must have length == n_lat * n_lon.
        # `spatial_variables` entries must also be covered by `variables`.
        type: "bridgescaler_transform"
        args:
            scaler_path: "/path/to/scaler.json"
            variables: []
            method: "transform"
            spatial_variables:
                - "cesm/prognostic/2d/some_var"
    """

    def __init__(
        self,
        scaler_path: str,
        variables: list[str],
        method: str = "transform",
        scaler_type: str = "standard",
        scaler_params=None,
        data_types: list[str] = None,
        spatial_variables: list[str] = None,
    ):
        super().__init__()
        self.variables = variables
        self.variables_expanded = False
        self.method = method
        self.scaler_path = expandvars(scaler_path)
        self.data_types = data_types
        # Full keys or partial paths of variables that use grid-wise (per-gridpoint)
        # scaling instead of per-level scaling. Must also be selected by `variables`.
        self.spatial_variables = spatial_variables or []
        if scaler_params is None:
            scaler_params = {}
        # bridgescaler defaults to channels_last=True, but CREDIT tensors are always
        # channels-first — leaving this unset silently fits statistics over the
        # spatial axis instead of the channel axis. Default it to False here unless
        # a config explicitly overrides it.
        scaler_params.setdefault("channels_last", False)
        self.scaler_params = scaler_params
        # ``scaler`` holds the nested dict of fitted scalers used for transform /
        # inverse_transform (loaded from disk, or accumulated by fit_scaler_batch).
        # ``scaler_template`` is the single unfitted prototype used to fit new data.
        if exists(self.scaler_path):
            self.scaler = load_scaler_dict(self.scaler_path)
            self.scaler_template = None
        else:
            full_scaler_path = self.scaler_path
            makedirs(full_scaler_path.rsplit("/", 1)[0], exist_ok=True)
            self.scaler = None
            self.scaler_template = _SCALER_REGISTRY[scaler_type](**scaler_params)

    def _expand_variables(self, batch: dict) -> None:
        self.variables = _parse_variable_selection(self.variables, batch, self.data_types)
        if self.spatial_variables:
            self.spatial_variables = _parse_variable_selection(self.spatial_variables, batch, self.data_types)
            missing = set(self.spatial_variables) - set(self.variables)
            if missing:
                raise ValueError(f"spatial_variables must also be selected by `variables` (missing: {missing}).")
        self.variables_expanded = True

    def forward(self, batch: dict) -> dict:
        if not self.variables_expanded:
            self._expand_variables(batch)
        batch = self._copy_batch(batch)  # shallow copy — avoids mutating the caller's dict
        if self.data_types is not None:
            # Slice to the requested data types — useful in multi-step training where
            # the input is already scaled but the target still needs to be scaled.
            sub_batch = {dt: batch[dt] for dt in self.data_types if dt in batch}
            sub_batch, spatial_shapes = _flatten_spatial_tensors(sub_batch, self.spatial_variables)
            scaled = scale_var_dict(sub_batch, self.scaler, self.method, self.variables)
            scaled = _unflatten_spatial_tensors(scaled, spatial_shapes)
            batch.update(scaled)  # write the scaled data types back into the full batch
            return batch
        batch, spatial_shapes = _flatten_spatial_tensors(batch, self.spatial_variables)
        scaled = scale_var_dict(batch, self.scaler, self.method, self.variables)
        return _unflatten_spatial_tensors(scaled, spatial_shapes)

    def fit_scaler_batch(self, batch: dict) -> dict:
        """
        Fit the scaler dictionary to a batch of data. This will usually be called with `credit preprocess`. Repeated
        calls to fit_scaler_batch will perform a running average of the scaler parameters.

        Args:
            batch (dict): state dictionary

        Returns:
            dict: The accumulated nested dict of fitted scalers
            (`scaler[data_type][source][var_key]`) merged across every call so far.
            The same dict is stored on `self.scaler`.
        """
        if self.scaler_template is None:
            raise ValueError(
                f"Cannot fit: a scaler already exists at '{self.scaler_path}'. Remove it to refit from scratch."
            )
        if not self.variables_expanded:
            self._expand_variables(batch)
        # Fit only the requested data types; if data_types is None, fit the full batch.
        fit_batch = {dt: batch[dt] for dt in self.data_types if dt in batch} if self.data_types is not None else batch
        fit_batch, _ = _flatten_spatial_tensors(fit_batch, self.spatial_variables)
        fitted = scale_var_dict(fit_batch, self.scaler_template, "fit", self.variables)
        # Merge this batch's fit into the running accumulation (running average of
        # the scaler statistics across batches).
        self.scaler = fitted if self.scaler is None else _combine_scaler_dicts(self.scaler, fitted)
        return self.scaler

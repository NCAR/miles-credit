"""Unit tests for ``credit check`` (credit/cli/_check.py).

Every test builds a config dict in memory and runs the checks against it — no
data files, no network, no GPU.  The baseline config below is deliberately
clean, so each test can introduce exactly one defect and assert that it is
found (and, just as importantly, that a clean config stays silent).
The exception is the final section, which checks the shipped example YAMLs.
"""

import argparse
import copy
import json
from pathlib import Path

import pytest
import yaml

from credit.cli import _Report, _check, _run_checks


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _base_conf(save_loc):
    """A minimal but *valid* gen2 config: 2 levels, 1 source, BaseLoss + twin."""
    scaler = str(save_loc / "scaler.json")
    return {
        "save_loc": str(save_loc),
        "data": {
            "source": {
                "ERA5": {
                    "dataset_type": "local",
                    "level_coord": "level",
                    "levels": [1, 2],
                    "variables": {
                        "prognostic": {"vars_3D": ["T", "Q"], "vars_2D": ["SP"]},
                        "diagnostic": {"vars_2D": ["TP"]},
                        "dynamic_forcing": {"vars_2D": ["tisr"]},
                        "static": {"vars_2D": ["lsm"]},
                    },
                }
            },
            "start_datetime": "2000-01-01",
            "end_datetime": "2000-12-31",
            "timestep": "6h",
            "history_len": 1,
            "forecast_len": 1,
        },
        "trainer": {
            "type": "gen2",
            "parallelism": {"data": "fsdp2", "tensor": 1, "domain": 1},
            "use_scheduler": True,
            "scheduler": {
                "scheduler_type": "linear-warmup-cosine",
                "warmup_steps": 10,
                "total_steps": 100,
                "min_lr": 1.0e-5,
            },
        },
        "model": {
            "type": "wxformer",
            "frames": 1,
            "image_height": 64,
            "image_width": 64,
            "levels": 2,
            "channels": 2,  # T, Q
            "surface_channels": 1,  # SP
            "input_only_channels": 2,  # tisr + lsm
            "output_only_channels": 1,  # TP
            # Statically valid: 4 stages, and 64x64 divides by the lcm the
            # strides and window sizes require.  (Not tuned to be *buildable* —
            # these tests exercise the static checks, not model construction.)
            "dim": [32, 64, 128, 256],
            "depth": [1, 1, 1, 1],
            "cross_embed_strides": [2, 2, 2, 2],
            "cross_embed_kernel_sizes": [[4, 8], [4, 4], [4, 4], [4, 4]],
            "global_window_size": [4, 2, 1, 1],
            "local_window_size": 4,
        },
        "preblocks": {"per_step": {"concat": {"type": "concat"}}},
        "postblocks": {
            "per_step": {
                "reconstruct": {"type": "reconstruct", "args": {"detach": False}},
                "scaler": {
                    "type": "bridgescaler_transform",
                    "args": {"scaler_path": scaler, "variables": [], "method": "inverse_transform"},
                },
                "reconstruct_target": {
                    "type": "reconstruct",
                    "args": {"in_key": "y", "out_key": "y_target_processed"},
                },
                "scaler_target": {
                    "type": "bridgescaler_transform",
                    "args": {
                        "scaler_path": scaler,
                        "variables": [],
                        "method": "inverse_transform",
                        "key": "y_target_processed",
                    },
                },
            }
        },
        "loss": {"type": "base", "args": {"training_loss": "mse", "scaler_path": scaler}},
    }


def _run(conf, deep=False):
    rep = _Report("test.yml")
    _run_checks(conf, rep, deep=deep)
    return rep


def _wheres(rep, severity="error"):
    return {f.where for f in rep.findings if f.severity == severity}


def _text(rep, severity="error"):
    """All rendered text for a severity — message *and* fix, as the user sees it."""
    return "\n".join(f"{f.message}\n{f.fix or ''}" for f in rep.findings if f.severity == severity)


@pytest.fixture
def conf(tmp_path):
    return _base_conf(tmp_path)


# ===========================================================================
# Baseline
# ===========================================================================


def test_clean_config_reports_no_errors(conf):
    """The whole point: a valid config must stay silent."""
    rep = _run(conf)
    assert _wheres(rep) == set(), _text(rep)
    assert rep.exit_code() == 0


def test_missing_scaler_is_info_not_a_warning(conf):
    """A not-yet-fitted scaler is expected before `credit preprocess`."""
    rep = _run(conf)
    assert any("scaler_path" in w for w in _wheres(rep, "info"))
    assert not any("scaler_path" in w for w in _wheres(rep, "warning"))
    assert rep.exit_code() == 0
    assert rep.exit_code(strict=True) == 0


# ===========================================================================
# Structure and registries
# ===========================================================================


def test_missing_required_section(conf):
    del conf["model"]
    assert "model" in _wheres(_run(conf))


def test_unknown_top_level_key_warns(conf):
    conf["modle"] = {}
    rep = _run(conf)
    assert "modle" in _wheres(rep, "warning")


def test_unknown_model_type_suggests_nearest(conf):
    conf["model"]["type"] = "wxformr"
    rep = _run(conf)
    assert "model.type" in _wheres(rep)
    assert "wxformer" in _text(rep)


def test_model_moved_to_credit_zoo_points_at_custom_objects(conf):
    conf["model"]["type"] = "unet"
    rep = _run(conf)
    assert "model.type" in _wheres(rep)
    text = _text(rep)
    assert "credit-zoo" in text
    assert "module_path: credit_zoo.models.unet.unet" in text


def test_unknown_dataset_type_suggests_nearest(conf):
    conf["data"]["source"]["ERA5"]["dataset_type"] = "arco_era"
    rep = _run(conf)
    assert "data.source.ERA5.dataset_type" in _wheres(rep)
    assert "arco_era5" in _text(rep)


def test_unknown_postblock_type_suggests_nearest(conf):
    conf["postblocks"]["per_step"]["x"] = {"type": "mslp_diagnstic"}
    rep = _run(conf)
    assert "postblocks.per_step.x" in _wheres(rep)
    assert "mslp_diagnostic" in _text(rep)


def test_unknown_block_section_rejected(conf):
    conf["postblocks"]["every_step"] = {}
    assert "postblocks.every_step" in _wheres(_run(conf))


def test_data_only_fragment_is_noted_not_error_spammed(conf):
    """config/gen_2/examples/multi_source_data.yml documents data only, by design."""
    for key in ("model", "trainer", "loss", "postblocks"):
        conf.pop(key, None)
    rep = _run(conf)
    assert _wheres(rep) == set(), _text(rep)
    assert "config" in {f.where for f in rep.findings if f.severity == "info"}


def test_incomplete_config_with_a_trainer_still_errors(conf):
    """Having a trainer but no model is an incomplete config, not a fragment."""
    del conf["model"]
    assert "model" in _wheres(_run(conf))


def test_gen1_config_short_circuits(conf):
    conf["trainer"]["type"] = "era5"
    rep = _run(conf)
    assert "trainer.type" in _wheres(rep, "warning")
    assert _wheres(rep) == set()  # gen2-only checks skipped, not misreported


# ===========================================================================
# Block argument binding — the check that catches misplaced args
# ===========================================================================


def test_postblock_scaler_rejects_preblock_only_args(conf):
    """scaler_type/scaler_params are preblock-only; the postblock has no such kwargs."""
    conf["postblocks"]["per_step"]["scaler"]["args"]["scaler_type"] = "standard"
    rep = _run(conf)
    assert "postblocks.per_step.scaler" in _wheres(rep)
    assert "scaler_type" in _text(rep)


def test_preblock_scaler_accepts_scaler_params(conf):
    """The same keys ARE valid on the preblock — no false positive."""
    conf["preblocks"]["per_step"]["norm"] = {
        "type": "bridgescaler_transform",
        "args": {
            "scaler_path": str(conf["save_loc"] + "/scaler.json"),
            "variables": [],
            "scaler_type": "standard",
            "scaler_params": {"channels_last": False},
            "method": "transform",
        },
    }
    assert "preblocks.per_step.norm" not in _wheres(_run(conf))


def _two_preblock_scalers(conf, path_a, path_b):
    """Add standard + quantile scaler preblocks on disjoint variables."""
    conf["preblocks"]["per_step"]["scaler_standard"] = {
        "type": "bridgescaler_transform",
        "args": {"scaler_path": path_a, "variables": ["ERA5/prognostic"], "scaler_type": "standard"},
    }
    conf["preblocks"]["per_step"]["scaler_quantile"] = {
        "type": "bridgescaler_transform",
        "args": {"scaler_path": path_b, "variables": ["ERA5/diagnostic"], "scaler_type": "quantile"},
    }


def test_two_preblock_scalers_distinct_paths_ok(conf, tmp_path):
    """Standard + quantile scaler preblocks with their own paths are valid."""
    _two_preblock_scalers(conf, str(tmp_path / "std.json"), str(tmp_path / "quant.json"))
    assert not any("scaler_standard" in w or "scaler_quantile" in w for w in _wheres(_run(conf)))


def test_two_preblock_scalers_shared_path_errors(conf, tmp_path):
    """Two scaler preblocks writing to the same scaler_path is an error."""
    shared = str(tmp_path / "shared.json")
    _two_preblock_scalers(conf, shared, shared)
    rep = _run(conf)
    assert "preblocks.per_step.scaler_quantile" in _wheres(rep)
    assert "distinct scaler_path" in _text(rep)


def test_postblock_spatial_variables_matches_preblock_ok(conf):
    """Same spatial_variables on the fitting preblock and the applying postblock: no error."""
    conf["preblocks"]["per_step"]["scaler"] = {
        "type": "bridgescaler_transform",
        "args": {
            "scaler_path": conf["postblocks"]["per_step"]["scaler"]["args"]["scaler_path"],
            "variables": [],
            "method": "transform",
            "spatial_variables": ["ERA5/prognostic/2d/SP"],
        },
    }
    conf["postblocks"]["per_step"]["scaler"]["args"]["spatial_variables"] = ["ERA5/prognostic/2d/SP"]
    # scaler_target shares the same scaler_path (it inverse-transforms the target twin),
    # so it must match too, or it would trip the same check.
    conf["postblocks"]["per_step"]["scaler_target"]["args"]["spatial_variables"] = ["ERA5/prognostic/2d/SP"]
    rep = _run(conf)
    assert "postblocks.per_step.scaler" not in _wheres(rep)
    assert "postblocks.per_step.scaler_target" not in _wheres(rep)


def test_postblock_spatial_variables_mismatch_errors(conf):
    """The postblock applies a variable grid-wise that the preblock never fit that way —
    this is exactly the bug reported by Yan Xie (OU): it passes `credit check` silently
    today and only fails once training reaches the first batch."""
    scaler_path = conf["postblocks"]["per_step"]["scaler"]["args"]["scaler_path"]
    conf["preblocks"]["per_step"]["scaler"] = {
        "type": "bridgescaler_transform",
        "args": {"scaler_path": scaler_path, "variables": [], "method": "transform"},
    }
    conf["postblocks"]["per_step"]["scaler"]["args"]["spatial_variables"] = ["ERA5/prognostic/2d/SP"]
    rep = _run(conf)
    assert "postblocks.per_step.scaler" in _wheres(rep)
    assert "spatial_variables" in _text(rep)


def _spatial_preblock_and_flatten(conf, flatten_spatial):
    """Spatial-SP preblock + matching scaler postblocks, plus a flatten_to_tensor
    block on the same scaler_path with *flatten_spatial* as its spatial_variables."""
    scaler_path = conf["postblocks"]["per_step"]["scaler"]["args"]["scaler_path"]
    spatial = ["ERA5/prognostic/2d/SP"]
    conf["preblocks"]["per_step"]["scaler"] = {
        "type": "bridgescaler_transform",
        "args": {"scaler_path": scaler_path, "variables": [], "method": "transform", "spatial_variables": spatial},
    }
    conf["postblocks"]["per_step"]["scaler"]["args"]["spatial_variables"] = spatial
    conf["postblocks"]["per_step"]["scaler_target"]["args"]["spatial_variables"] = spatial
    flatten_args = {"scaler_path": scaler_path, "variables": [], "method": "transform"}
    if flatten_spatial is not None:
        flatten_args["spatial_variables"] = flatten_spatial
    conf["postblocks"]["per_step"]["flatten"] = {"type": "flatten_to_tensor", "args": flatten_args}


def test_flatten_to_tensor_spatial_variables_matches_preblock_ok(conf):
    """flatten_to_tensor naming the same spatial_variables as the fitting preblock: no error."""
    _spatial_preblock_and_flatten(conf, ["ERA5/prognostic/2d/SP"])
    assert "postblocks.per_step.flatten" not in _wheres(_run(conf))


def test_flatten_to_tensor_missing_spatial_variables_errors(conf):
    """flatten_to_tensor forward-scales with a grid-wise scaler but omits
    spatial_variables — it would fail the column-count check on the first batch."""
    _spatial_preblock_and_flatten(conf, None)
    rep = _run(conf)
    assert "postblocks.per_step.flatten" in _wheres(rep)
    assert "spatial_variables" in _text(rep)


def _water_fixer_block(**units):
    args = {
        "q_var": "ERA5/prognostic/3d/Q",
        "sp_var": "ERA5/prognostic/2d/SP",
        "precip_var": "ERA5/diagnostic/2d/TP",
        "evapor_var": "ERA5/diagnostic/2d/TP",
        "lead_time_periods": 6,
        **units,
    }
    return {"type": "global_water_fixer", "args": args}


def test_water_fixer_valid_units_ok(conf):
    conf["postblocks"]["per_step"]["water"] = _water_fixer_block(
        precip_units="m s-1", evapor_units="kg m-2 s-1", evapor_positive_up=True
    )
    rep = _run(conf)
    assert not any(w.startswith("postblocks.per_step.water") for w in _wheres(rep)), _text(rep)


def test_water_fixer_unknown_units_errors(conf):
    conf["postblocks"]["per_step"]["water"] = _water_fixer_block(precip_units="m/s")
    rep = _run(conf)
    assert "postblocks.per_step.water.args.precip_units" in _wheres(rep)
    assert "'m s-1'" in _text(rep)


def test_net_energy_fixer_unknown_flux_units_errors(conf):
    conf["postblocks"]["per_step"]["energy"] = {"type": "GlobalNetEnergyFixer", "args": {"flux_units": "W/m2"}}
    rep = _run(conf)
    assert "postblocks.per_step.energy.args.flux_units" in _wheres(rep)


def test_block_without_type(conf):
    conf["postblocks"]["per_step"]["x"] = {"args": {}}
    assert "postblocks.per_step.x" in _wheres(_run(conf))


# ===========================================================================
# Data source checks
# ===========================================================================


def test_empty_levels_list_is_an_error(conf):
    """`levels: []` selects zero levels — the key-presence trap."""
    conf["data"]["source"]["ERA5"]["levels"] = []
    rep = _run(conf)
    assert "data.source.ERA5.levels" in _wheres(rep)
    assert "ZERO" in _text(rep)


def test_unknown_field_type_suggests_nearest(conf):
    conf["data"]["source"]["ERA5"]["variables"]["prognostc"] = None
    rep = _run(conf)
    assert "data.source.ERA5.variables.prognostc" in _wheres(rep)
    assert "prognostic" in _text(rep)


def test_gen1_forecast_len_zero(conf):
    conf["data"]["forecast_len"] = 0
    rep = _run(conf)
    assert "data.forecast_len" in _wheres(rep)
    assert "gen1" in _text(rep)


def test_frames_history_len_mismatch_warns(conf):
    conf["data"]["history_len"] = 2
    assert "model.frames" in _wheres(_run(conf), "warning")


def test_partial_validation_data_rejected(conf):
    conf["validation_data"] = {"start_datetime": "2001-01-01"}
    rep = _run(conf)
    assert "validation_data" in _wheres(rep)
    assert "forecast_len" in _text(rep)


def test_complete_validation_data_accepted(conf):
    conf["validation_data"] = dict(conf["data"], start_datetime="2001-01-01")
    assert "validation_data" not in _wheres(_run(conf))


def test_data_valid_alias_warns(conf):
    """The gen2 loader reads validation_data; data_valid alone is silently ignored."""
    conf["data_valid"] = dict(conf["data"])
    assert "data_valid" in _wheres(_run(conf), "warning")


# ===========================================================================
# Model geometry and channel counts
# ===========================================================================


@pytest.mark.parametrize(
    "key,bad,expected",
    [
        ("channels", 3, 2),
        ("surface_channels", 2, 1),
        ("input_only_channels", 5, 2),
        ("output_only_channels", 0, 1),
    ],
)
def test_channel_count_mismatch(conf, key, bad, expected):
    conf["model"][key] = bad
    rep = _run(conf)
    assert f"model.{key}" in _wheres(rep)
    assert f"{key}: {expected}" in _text(rep)


@pytest.mark.parametrize("key", ["dim", "depth", "global_window_size", "cross_embed_strides"])
def test_wrong_stage_count(conf, key):
    """CrossFormer asserts len(...) == 4 with no message; catch it statically."""
    conf["model"][key] = [2, 2]
    rep = _run(conf)
    assert f"model.{key}" in _wheres(rep)
    assert "exactly 4" in _text(rep)


def test_flat_dim_breaks_the_decoder_groupnorm(conf):
    """dim[0] is used as GroupNorm num_groups against dim[-1]//8 channels."""
    conf["model"]["dim"] = [256, 256, 256, 256]
    rep = _run(conf)
    assert "model.dim" in _wheres(rep)
    assert "[32, 64, 128, 256]" in _text(rep)  # suggested pyramid


@pytest.mark.parametrize("dim", [[32, 64, 128, 256], [128, 256, 512, 1024], [256, 512, 1024, 2048]])
def test_pyramid_dims_accepted(conf, dim):
    """The shape every other config in the repo uses must not be flagged."""
    conf["model"]["dim"] = dim
    assert "model.dim" not in _wheres(_run(conf))


def test_scalar_stage_value_is_accepted(conf):
    """cast_tuple broadcasts a scalar to all 4 stages, so a scalar is fine."""
    conf["model"]["depth"] = 2
    assert "model.depth" not in _wheres(_run(conf))


def test_model_levels_mismatch(conf):
    conf["model"]["levels"] = 7
    rep = _run(conf)
    assert "model.levels" in _wheres(rep)


def _cubed_model(conf, tmp_path, grid="ne120", **overrides):
    """Swap in a cubed_wxformer whose adjacency file auto-detects next to se_index."""
    se_index = tmp_path / f"se_index_{grid}.npy"
    se_index.touch()
    (tmp_path / f"se_face_adjacency_{grid}.npz").touch()
    model = {k: conf["model"][k] for k in ("frames", "levels", "channels", "surface_channels")}
    model.update(input_only_channels=2, output_only_channels=1)
    model.update(type="cubed_wxformer", se_index_path=str(se_index), **overrides)
    conf["model"] = model
    return conf


def test_cubed_wxformer_halo_requires_scrip_path(conf, tmp_path):
    rep = _run(_cubed_model(conf, tmp_path))
    assert "model.scrip_path" in _wheres(rep), _text(rep)


def test_cubed_wxformer_scrip_path_must_exist(conf, tmp_path):
    rep = _run(_cubed_model(conf, tmp_path, scrip_path=str(tmp_path / "missing_scrip.nc")))
    assert "model.scrip_path" in _wheres(rep)
    assert "File not found" in _text(rep)


def test_cubed_wxformer_scrip_path_present_is_clean(conf, tmp_path):
    scrip = tmp_path / "ne120np4_scrip.nc"
    scrip.touch()
    rep = _run(_cubed_model(conf, tmp_path, scrip_path=str(scrip)))
    assert "model.scrip_path" not in _wheres(rep), _text(rep)


def test_cubed_wxformer_without_halo_needs_no_scrip_path(conf, tmp_path):
    rep = _run(_cubed_model(conf, tmp_path, halo_size=0))
    assert "model.scrip_path" not in _wheres(rep), _text(rep)


def test_cubed_wxformer_linear_halo_needs_no_scrip_path(conf, tmp_path):
    rep = _run(_cubed_model(conf, tmp_path, halo_geometry="linear"))
    assert "model.scrip_path" not in _wheres(rep), _text(rep)
    assert "model.halo_geometry" not in _wheres(rep), _text(rep)


def test_cubed_wxformer_unknown_halo_geometry(conf, tmp_path):
    rep = _run(_cubed_model(conf, tmp_path, halo_geometry="bilinear"))
    assert "model.halo_geometry" in _wheres(rep), _text(rep)


def test_cubed_wxformer_scrip_required_on_other_resolutions(conf, tmp_path):
    """Adjacency auto-detect follows the se_index name, so ne30 is caught too."""
    rep = _run(_cubed_model(conf, tmp_path, grid="ne30"))
    assert "model.scrip_path" in _wheres(rep), _text(rep)


def test_three_dimensional_input_only_vars_count_per_level(conf):
    """A 3D static variable contributes n_levels channels, not one."""
    conf["data"]["source"]["ERA5"]["variables"]["static"]["vars_3D"] = ["soil"]
    rep = _run(conf)
    assert "model.input_only_channels" in _wheres(rep)
    assert "input_only_channels: 4" in _text(rep)  # 2 + 2 levels


def _arco_geometry(conf, **overrides):
    conf["model"].update(
        image_height=721,
        image_width=1440,
        cross_embed_strides=[2, 2, 2, 2],
        cross_embed_kernel_sizes=[[4, 8, 16, 32], [4, 4], [4, 4], [4, 4]],
        global_window_size=[8, 4, 2, 1],
        local_window_size=4,
        **overrides,
    )
    return conf


def test_indivisible_grid_reports_the_failing_stage(conf):
    """Verified against a real forward pass: 721x1440 dies at stage 2 (90x180, window 4)."""
    rep = _run(_arco_geometry(conf))
    assert "model.padding_conf" in _wheres(rep)
    text = _text(rep)
    assert "Stage 2" in text and "90x180" in text and "local_window_size = 4" in text


def test_padding_makes_grid_valid(conf):
    """768x1472 is what the arco config actually uses, and it forwards cleanly."""
    _arco_geometry(conf, padding_conf={"activate": True, "mode": "earth", "pad_lat": [23, 24], "pad_lon": [16, 16]})
    assert "model.padding_conf" not in _wheres(_run(conf))


def test_odd_padded_grid_is_accepted_when_it_floors_cleanly(conf):
    """Regression: conv striding FLOORS, so an odd 801 lands on 400 and is fine.

    Confirmed by running a real forward pass at 801x1600 with these settings.
    """
    conf["model"].update(
        image_height=721,
        image_width=1440,
        cross_embed_strides=[2, 2, 2, 2],
        cross_embed_kernel_sizes=[[2, 4, 6, 8], [2, 4], [2, 4], [2, 4]],
        global_window_size=[10, 5, 2, 1],
        local_window_size=10,
        padding_conf={"activate": True, "mode": "earth", "pad_lat": [40, 40], "pad_lon": [80, 80]},
    )
    assert "model.padding_conf" not in _wheres(_run(conf)), _text(_run(conf))


def test_suggested_padding_actually_fixes_the_geometry(conf):
    """Whatever padding the fix proposes must itself pass the check."""
    import re

    rep = _run(_arco_geometry(conf))
    fix = next(f.fix for f in rep.findings if f.where == "model.padding_conf")
    pads = {k: [int(a), int(b)] for k, a, b in re.findall(r"(pad_lat|pad_lon): \[(\d+), (\d+)\]", fix)}
    assert set(pads) == {"pad_lat", "pad_lon"}, f"fix should pad both dimensions: {fix}"
    _arco_geometry(conf, padding_conf={"activate": True, "mode": "earth", **pads})
    assert "model.padding_conf" not in _wheres(_run(conf))


# ===========================================================================
# BaseLoss postblock pipeline
# ===========================================================================


def test_missing_target_twin(conf):
    del conf["postblocks"]["per_step"]["reconstruct_target"]
    del conf["postblocks"]["per_step"]["scaler_target"]
    rep = _run(conf)
    assert "postblocks.per_step" in _wheres(rep)
    assert "y_target_processed" in _text(rep)


def test_detach_true_kills_gradients(conf):
    conf["postblocks"]["per_step"]["reconstruct"]["args"]["detach"] = True
    rep = _run(conf)
    assert "postblocks.per_step.reconstruct" in _wheres(rep)
    assert "learns nothing" in _text(rep)


def test_detach_omitted_defaults_to_true(conf):
    del conf["postblocks"]["per_step"]["reconstruct"]["args"]
    assert "postblocks.per_step.reconstruct" in _wheres(_run(conf))


def test_unit_transform_missing_from_twin(conf):
    """An exp_transform on the prediction but not the target compares log vs linear."""
    conf["postblocks"]["per_step"]["exp"] = {"type": "exp_transform", "args": {"variables": ["ERA5/prognostic/2d/SP"]}}
    rep = _run(conf)
    assert "postblocks.per_step" in _wheres(rep)
    assert "exp_transform" in _text(rep)


def test_unit_transform_mirrored_is_accepted(conf):
    for key, name in (("y_processed", "exp"), ("y_target_processed", "exp_target")):
        conf["postblocks"]["per_step"][name] = {
            "type": "exp_transform",
            "args": {"variables": ["ERA5/prognostic/2d/SP"], "key": key},
        }
    assert "postblocks.per_step" not in _wheres(_run(conf))


def test_computed_diagnostic_without_twin(conf):
    conf["postblocks"]["per_step"]["mslp"] = {"type": "mslp_diagnostic"}
    rep = _run(conf)
    assert "postblocks.per_step.mslp" in _wheres(rep)
    assert "include_computed_diagnostics" in _text(rep)


def test_computed_diagnostic_opt_out(conf):
    conf["postblocks"]["per_step"]["mslp"] = {"type": "mslp_diagnostic"}
    conf["loss"]["args"]["include_computed_diagnostics"] = False
    assert "postblocks.per_step.mslp" not in _wheres(_run(conf))


def test_inverse_variance_without_scaler_path(conf):
    del conf["loss"]["args"]["scaler_path"]
    rep = _run(conf)
    assert "loss.args.scaler_path" in _wheres(rep)


def test_latitude_weights_required_when_enabled(conf):
    conf["loss"]["args"]["use_latitude_weights"] = True
    assert "loss.args.latitude_weights" in _wheres(_run(conf))


def test_non_base_loss_skips_twin_checks(conf):
    """Only BaseLoss needs the twin; other losses must not be nagged about it."""
    conf["loss"] = {"type": "mse"}
    del conf["postblocks"]["per_step"]["reconstruct_target"]
    del conf["postblocks"]["per_step"]["scaler_target"]
    assert "postblocks.per_step" not in _wheres(_run(conf))


# ===========================================================================
# Trainer
# ===========================================================================


def test_missing_parallelism_block(conf):
    del conf["trainer"]["parallelism"]
    assert "trainer.parallelism" in _wheres(_run(conf))


def test_invalid_parallelism_mode(conf):
    conf["trainer"]["parallelism"]["data"] = "fsdp3"
    assert "trainer.parallelism" in _wheres(_run(conf))


def test_unknown_scheduler_type(conf):
    conf["trainer"]["scheduler"]["scheduler_type"] = "cosine"
    rep = _run(conf)
    assert "trainer.scheduler.scheduler_type" in _wheres(rep)
    assert "cosine-annealing" in _text(rep)


def test_misspelled_scheduler_arg(conf):
    conf["trainer"]["scheduler"]["warmup_stpes"] = 10
    rep = _run(conf)
    assert "trainer.scheduler" in _wheres(rep)
    assert "warmup_stpes" in _text(rep)


@pytest.mark.parametrize(
    "args, message",
    [
        ({}, None),
        ({"decay": "linear"}, None),
        ({"warmup_steps": 50}, "warmup_steps <= decay_start"),
        ({"decay": "cosine"}, "decay must be one of"),
    ],
)
def test_warmup_stable_decay_scheduler(conf, args, message):
    conf["trainer"]["scheduler"] = {
        "scheduler_type": "warmup-stable-decay",
        "warmup_steps": 10,
        "decay_start": 40,
        "total_steps": 50,
        "min_lr": 1.0e-5,
        **args,
    }
    rep = _run(conf)
    if message is None:
        assert not any(w.startswith("trainer.scheduler") for w in _wheres(rep))
    else:
        assert "trainer.scheduler" in _wheres(rep)
        assert message in _text(rep)


def test_scheduler_missing_required_argument(conf):
    conf["trainer"]["scheduler"] = {"scheduler_type": "warmup-stable-decay", "warmup_steps": 10, "decay_start": 40}
    rep = _run(conf)
    assert "trainer.scheduler" in _wheres(rep)
    assert "total_steps" in _text(rep)


def test_num_epoch_exceeding_epochs_warns(conf):
    conf["trainer"]["epochs"] = 2
    conf["trainer"]["num_epoch"] = 5
    assert "trainer.num_epoch" in _wheres(_run(conf), "warning")


@pytest.mark.parametrize(
    "value, trainer_updates, severity",
    [
        (4, {}, None),
        (-1, {}, "error"),
        (True, {}, "error"),  # a bool is not a count
        (4, {"type": "era5-diffusion"}, "warning"),  # non-gen2 trainers ignore it
        (4, {"parallelism": None, "mode": "fsdp"}, "error"),  # legacy FSDP refuses to start
    ],
    ids=["gen2", "negative", "bool", "non_gen2_trainer", "legacy_fsdp"],
)
def test_checkpoints_per_epoch(conf, value, trainer_updates, severity):
    trainer = conf["trainer"]
    trainer["checkpoints_per_epoch"] = value
    for key, val in trainer_updates.items():
        if val is None:
            trainer.pop(key, None)
        else:
            trainer[key] = val
    rep = _run(conf)
    flagged = {sev for sev in ("error", "warning") if "trainer.checkpoints_per_epoch" in _wheres(rep, sev)}
    assert flagged == ({severity} if severity else set())


def test_removed_ensemble_gen2_trainer_points_to_ring_crps(conf):
    conf["trainer"]["type"] = "ensemble-gen2"
    rep = _run(conf)
    assert "trainer.type" in _wheres(rep)
    assert "ring-crps" in _text(rep)


def test_ensemble_gen1_is_treated_as_gen1(conf):
    conf["trainer"]["type"] = "ensemble-gen1"
    rep = _run(conf)
    assert "trainer.type" in _wheres(rep, "warning")
    assert _wheres(rep) == set()


@pytest.mark.parametrize("value", [True, False, ["Transformer", "UpBlock"]])
def test_activation_checkpoint_accepts_bool_or_class_names(conf, value):
    conf["trainer"]["activation_checkpoint"] = value
    assert "trainer.activation_checkpoint" not in _wheres(_run(conf))


@pytest.mark.parametrize("value", ["Transformer", [1, 2]])
def test_activation_checkpoint_rejects_other_values(conf, value):
    conf["trainer"]["activation_checkpoint"] = value
    assert "trainer.activation_checkpoint" in _wheres(_run(conf))


def test_gradient_checkpointing_key_warns(conf):
    conf["trainer"]["gradient_checkpointing"] = True
    rep = _run(conf)
    assert "trainer.gradient_checkpointing" in _wheres(rep, "warning")
    assert "activation_checkpoint" in _text(rep, "warning")


# ===========================================================================
# Channel schema drift
# ===========================================================================


def test_stale_saved_schema_detected(conf, tmp_path):
    """Training loads the SAVED schema, so drift from the config must be loud."""
    from credit.datasets.gen_2.channel_utils import DEFAULT_SCHEMA_FILENAME, ChannelSchema

    schema = ChannelSchema.from_config(conf)
    schema.save(str(tmp_path / DEFAULT_SCHEMA_FILENAME))
    assert "save_loc" not in _wheres(_run(conf))  # in sync

    conf["data"]["source"]["ERA5"]["variables"]["diagnostic"]["vars_2D"].append("SNOW")
    conf["model"]["output_only_channels"] = 2
    rep = _run(conf)
    assert "save_loc" in _wheres(rep)
    assert "disagrees" in _text(rep)


# ===========================================================================
# Driver, exit codes, and output formats
# ===========================================================================


def test_missing_file_errors(tmp_path):
    args = argparse.Namespace(config=str(tmp_path / "nope.yml"), deep=False, strict=False, json=False)
    with pytest.raises(SystemExit) as exc:
        _check(args)
    assert exc.value.code == 1


def test_malformed_yaml_reports_line(tmp_path, capsys):
    path = tmp_path / "bad.yml"
    path.write_text("data:\n  source:\n   - [unclosed\n")
    args = argparse.Namespace(config=str(path), deep=False, strict=False, json=False)
    with pytest.raises(SystemExit) as exc:
        _check(args)
    assert exc.value.code == 1
    assert "YAML failed to parse" in capsys.readouterr().out


def test_clean_config_exits_zero(tmp_path, capsys):
    path = tmp_path / "ok.yml"
    path.write_text(yaml.dump(_base_conf(tmp_path)))
    args = argparse.Namespace(config=str(path), deep=False, strict=False, json=False)
    with pytest.raises(SystemExit) as exc:
        _check(args)
    assert exc.value.code == 0
    assert "OK:" in capsys.readouterr().out


def test_json_output_is_parseable(tmp_path, capsys):
    conf = _base_conf(tmp_path)
    conf["model"]["type"] = "nope"
    path = tmp_path / "bad.yml"
    path.write_text(yaml.dump(conf))
    args = argparse.Namespace(config=str(path), deep=False, strict=False, json=True)
    with pytest.raises(SystemExit):
        _check(args)
    payload = json.loads(capsys.readouterr().out)
    assert payload["errors"] >= 1
    assert any(f["where"] == "model.type" for f in payload["findings"])


def test_a_crashing_check_does_not_hide_the_others(conf, monkeypatch):
    """One check raising must degrade to a warning, not abort the run."""
    import importlib

    # `from ._check import _check` in credit/cli/__init__.py rebinds the name to
    # the FUNCTION, so `credit.cli._check` as an attribute is not the module.
    # import_module returns the real module out of sys.modules.
    check_mod = importlib.import_module("credit.cli._check")

    # Named to match the attribute it replaces: findings are labelled with the
    # failing check's __name__, so a stub called "boom" would hide that.
    def _check_trainer(*_args, **_kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(check_mod, "_check_trainer", _check_trainer)
    conf["model"]["type"] = "wxformr"
    rep = _run(conf)
    assert "model.type" in _wheres(rep)
    assert "_check_trainer" in _wheres(rep, "warning")


def test_deep_skips_blocks_awaiting_preprocess(conf):
    """An unfitted scaler must not produce a second, noisier FileNotFoundError."""
    rep = _run(conf, deep=True)
    scaler_failures = [f for f in rep.findings if "scaler" in f.where and "failed to construct" in f.message]
    assert scaler_failures == [], _text(rep)
    assert not any("FileNotFoundError" in f.message for f in rep.findings), _text(rep)
    assert "--deep" in {f.where for f in rep.findings if f.severity == "info"}


def test_deep_constructs_blocks_that_do_not_need_a_scaler(conf, monkeypatch):
    """Blocks with no scaler dependency are genuinely instantiated in deep mode."""
    built = []
    import credit.postblock.reconstruct as reconstruct_mod

    original = reconstruct_mod.Reconstruct.__init__

    def spy(self, *args, **kwargs):
        built.append(kwargs)
        original(self, *args, **kwargs)

    monkeypatch.setattr(reconstruct_mod.Reconstruct, "__init__", spy)
    _run(conf, deep=True)
    assert {"detach": False} in built


def test_deep_reports_block_construction_failure(conf):
    conf["postblocks"]["per_step"]["exp"] = {
        "type": "exp_transform",
        "args": {"variables": [], "key": "y_target_processed", "base": "7"},  # base must be e/2/10
    }
    rep = _run(conf, deep=True)
    assert "postblocks.per_step.exp" in _wheres(rep)
    assert "failed to construct" in _text(rep)


def test_parser_wires_check_subcommand():
    from credit.cli import _build_parser

    args = _build_parser().parse_args(["check", "-c", "x.yml", "--deep", "--strict", "--json"])
    assert (args.command, args.config, args.deep, args.strict, args.json) == ("check", "x.yml", True, True, True)


def test_checks_do_not_mutate_the_config(conf):
    """A linter that edits its input would corrupt anything running after it."""
    before = copy.deepcopy(conf)
    _run(conf)
    assert conf == before


def test_plot_denorm_ready_clean_config_is_silent(conf):
    rep = _run(conf)
    assert not any("credit plot --denorm" in f.message for f in rep.findings), _text(rep, "warning")


def test_plot_denorm_is_info_without_inverse_scaler(conf):
    """Optional plotting flag: a config that trains in normalized space must not fail --strict."""
    per_step = conf["postblocks"]["per_step"]
    for name in [n for n, b in per_step.items() if b["type"] == "bridgescaler_transform"]:
        del per_step[name]
    rep = _run(conf)
    msgs = [f for f in rep.findings if "credit plot --denorm" in f.message]
    assert len(msgs) == 1 and msgs[0].severity == "info" and msgs[0].where == "postblocks.per_step", _text(rep, "info")


def test_plot_denorm_accepts_era5_normalizer(conf):
    per_step = conf["postblocks"]["per_step"]
    for name in [n for n, b in per_step.items() if b["type"] == "bridgescaler_transform"]:
        del per_step[name]
    conf["preblocks"]["per_step"] = {
        "norm": {"type": "era5_normalizer", "args": {"mean_path": "/m.nc", "std_path": "/s.nc"}},
        **conf["preblocks"]["per_step"],
    }
    rep = _run(conf)
    assert not any("credit plot --denorm" in f.message for f in rep.findings), _text(rep, "info")


@pytest.mark.parametrize(
    ("pbs", "env_account", "severity"),
    [
        ({"queue": "main"}, None, "warning"),  # submit would fail: nothing to charge
        ({"queue": "main"}, "ENV_ACCOUNT", "info"),  # $PBS_ACCOUNT covers it
        ({"queue": "main", "project": "ABCD0001"}, None, None),
        ({"queue": "main", "project": "ABCD0001"}, "ABCD0001", None),  # agree: nothing to say
        ({"queue": "main", "project": "ABCD0001"}, "ENV_ACCOUNT", "info"),  # config overrides env
        ({"queue": "main", "account": "ABCD0001"}, "ENV_ACCOUNT", "info"),  # alias too
    ],
)
def test_pbs_account_resolution(conf, monkeypatch, pbs, env_account, severity):
    if env_account:
        monkeypatch.setenv("PBS_ACCOUNT", env_account)
    else:
        monkeypatch.delenv("PBS_ACCOUNT", raising=False)
    conf["pbs"] = pbs
    rep = _run(conf)
    found = {f.severity for f in rep.findings if f.where == "pbs.project"}
    assert found == ({severity} if severity else set())


def test_slurm_only_block_reports_account(conf, monkeypatch):
    # A config with only a slurm: block (no pbs:) still gets its account reported.
    monkeypatch.setenv("SLURM_ACCOUNT", "m0000_g")
    conf.pop("pbs", None)
    conf["slurm"] = {"conda": "credit", "partition": "gpu"}
    found = [f for f in _run(conf).findings if f.where == "pbs.project"]
    assert [f.severity for f in found] == ["info"] and "m0000_g" in found[0].message


@pytest.mark.parametrize(("env_account", "needle"), [(None, "SLURM_ACCOUNT"), ("m0000_g", "m0000_g")])
def test_slurm_account_message_is_scheduler_aware(conf, monkeypatch, env_account, needle):
    # A Perlmutter block (written under pbs: by `credit begin`) resolves $SLURM_ACCOUNT, not $PBS_ACCOUNT.
    monkeypatch.setenv("PBS_ACCOUNT", "PBS_ONLY")
    if env_account:
        monkeypatch.setenv("SLURM_ACCOUNT", env_account)
    else:
        monkeypatch.delenv("SLURM_ACCOUNT", raising=False)
    conf["pbs"] = {"constraint": "gpu", "qos": "regular", "job_name": "j", "walltime": "01:00:00", "queue": "main"}
    found = [f for f in _run(conf).findings if f.where == "pbs.project"]
    assert [f.severity for f in found] == ["info"]
    text = found[0].message + (found[0].fix or "")
    assert needle in text and "PBS_ACCOUNT" not in text


@pytest.mark.parametrize(("env_account", "expect_info"), [(None, True), ("", True), ("ENV0001", False)])
def test_no_pbs_block_notes_missing_account(conf, monkeypatch, env_account, expect_info):
    # No pbs: block (e.g. a laptop config): INFO only, never a warning, and silent when $PBS_ACCOUNT is set.
    if env_account is None:
        monkeypatch.delenv("PBS_ACCOUNT", raising=False)
    else:
        monkeypatch.setenv("PBS_ACCOUNT", env_account)
    conf.pop("pbs", None)
    conf.pop("slurm", None)
    found = [f for f in _run(conf).findings if f.where == "pbs.project"]
    assert [f.severity for f in found] == (["info"] if expect_info else [])


# ===========================================================================
# wxformer_simple: data-derived model shapes
# ===========================================================================


def _simple_conf(conf, **model):
    conf["model"] = {"type": "wxformer_simple", "dim": 32, "depth": 1, **model}
    return conf


def test_wxformer_simple_without_channel_keys_is_clean(conf):
    rep = _run(_simple_conf(conf))
    assert _wheres(rep) == set(), _text(rep)
    assert "model" not in _wheres(rep, "warning")
    info = _text(rep, "info")
    # T, Q x 2 levels + SP + tisr + lsm = 7 in; T, Q x 2 levels + SP + TP = 6 out
    assert "7 input channel(s) x 1 frame(s) -> 6 output channel(s)" in info
    assert "multiple of 64" in info
    assert "dim 32/64/128/256" in info and "global windows 8/4/2/1" in info
    assert "stage-0 kernels [4, 8, 16, 32]" in info


def test_wxformer_simple_deep_builds_and_runs(conf):
    rep = _run(_simple_conf(conf), deep=True)
    assert "model" not in _wheres(rep), _text(rep)


def test_wxformer_simple_warns_about_redundant_keys(conf):
    rep = _run(_simple_conf(conf, image_height=721, image_width=1440))
    assert "model" in _wheres(rep, "warning")
    assert "image_height, image_width" in _text(rep, "warning")
    assert "768x1472" in _text(rep, "info")


def test_wxformer_simple_bad_architecture_is_an_error(conf):
    rep = _run(_simple_conf(conf, global_window_size=6))
    assert "model" in _wheres(rep)
    assert "multiple of 8" in _text(rep)


def test_wxformer_simple_per_stage_list_is_an_error(conf):
    rep = _run(_simple_conf(conf, depth=[2, 2, 8, 2], cross_embed_strides=[2, 2, 2, 2]))
    assert "model" in _wheres(rep)
    assert "cross_embed_strides" in _text(rep)


def test_wxformer_simple_unpaddable_grid_is_an_error(conf):
    rep = _run(_simple_conf(conf, image_height=20, image_width=64))
    assert "model.padding" in _wheres(rep)


# ===========================================================================
# Fitted scaler statistics
# ===========================================================================


def _write_standard_scaler(path, mean, var, data_type="target"):
    import torch
    from bridgescaler import save_scaler_dict
    from bridgescaler.distributed_tensor import DStandardScalerTensor

    s = DStandardScalerTensor(channels_last=False)
    s.mean_x_ = torch.tensor(mean, dtype=torch.float64)
    s.var_x_ = torch.tensor(var, dtype=torch.float64)
    s.x_columns_ = list(range(len(mean)))
    s.n_ = 10
    s._fit = True
    tree = {"ERA5": {"ERA5/prognostic/3d/Q": s}}
    save_scaler_dict({data_type: tree} if data_type else tree, str(path))


def test_scaler_with_healthy_stats_is_silent(conf, tmp_path):
    _write_standard_scaler(tmp_path / "scaler.json", [1.0, 2.0], [0.5, 0.1])
    rep = _run(conf)
    assert not any("NaN/inf statistic" in f.message for f in rep.findings), _text(rep)


def test_scaler_nan_or_zero_variance_levels_error(conf, tmp_path):
    """All-NaN levels at fit time (e.g. ARCO cloud cover aloft) leave mean 0/NaN, var 0."""
    _write_standard_scaler(tmp_path / "scaler.json", [0.0, float("nan"), 3.0], [0.0, float("nan"), 1.0])
    rep = _run(conf)
    msgs = [f.message for f in rep.findings if f.severity == "error" and "NaN/inf statistic" in f.message]
    assert len(msgs) == 1, _text(rep)
    assert "ERA5/prognostic/3d/Q" in msgs[0] and "channel/level: 1, 2" in msgs[0]


def test_scaler_stats_without_data_type_level(conf, tmp_path):
    """Post-only scaler files nest {source: {var: scaler}} with no input/target level."""
    _write_standard_scaler(tmp_path / "scaler.json", [0.0, 3.0], [0.0, 1.0], data_type=None)
    rep = _run(conf)
    assert not any("Check itself failed" in f.message for f in rep.findings), _text(rep, "warning")
    msgs = [f.message for f in rep.findings if f.severity == "error" and "NaN/inf statistic" in f.message]
    assert len(msgs) == 1 and "channel/level: 1" in msgs[0], _text(rep)


def _exp_transform_q(conf):
    for name, key in (("exp", "y_processed"), ("exp_target", "y_target_processed")):
        conf["postblocks"]["per_step"][name] = {
            "type": "exp_transform",
            "args": {"variables": ["ERA5/prognostic/3d/Q"], "key": key},
        }


def _log_variance_warnings(rep):
    return [f for f in rep.findings if f.severity == "warning" and f.where.endswith("var_weighting")]


def test_log_variance_weight_small_spread_is_silent(conf, tmp_path):
    """Surface-pressure-like log variances: first-order and lognormal agree."""
    _exp_transform_q(conf)
    _write_standard_scaler(tmp_path / "scaler.json", [5.0, 6.0], [0.01, 0.02])
    assert not _log_variance_warnings(_run(conf)), _text(_run(conf), "warning")


def test_log_variance_weight_large_spread_warns(conf, tmp_path):
    """Humidity-like log variances (> 2 near the surface) make the weight unreliable."""
    _exp_transform_q(conf)
    _write_standard_scaler(tmp_path / "scaler.json", [8.0, 12.0], [0.5, 3.0])
    found = _log_variance_warnings(_run(conf))
    assert len(found) == 1 and found[0].where == "loss.args.var_weighting", found
    assert "ERA5/prognostic/3d/Q" in found[0].message and "differ by" in found[0].message
    assert "variable_weights" in found[0].fix and "credit preprocess" in found[0].fix


def test_log_variance_weight_silent_with_exact_physical_stats(conf, tmp_path):
    """The scaler_physical.json sidecar from credit preprocess gives the exact variance."""
    _exp_transform_q(conf)
    _write_standard_scaler(tmp_path / "scaler.json", [8.0, 12.0], [0.5, 3.0])
    _write_standard_scaler(tmp_path / "scaler_physical.json", [1e-3, 2e-3], [1e-6, 4e-6])
    assert not _log_variance_warnings(_run(conf)), _text(_run(conf), "warning")


def test_log_variance_weight_skipped_without_inverse_variance(conf, tmp_path):
    _exp_transform_q(conf)
    _write_standard_scaler(tmp_path / "scaler.json", [8.0, 12.0], [0.5, 3.0])
    conf["loss"]["args"]["var_weighting"] = "none"
    assert not _log_variance_warnings(_run(conf))


def test_log_variance_weight_skipped_without_exp_transform(conf, tmp_path):
    """A log-space loss scores in log units, so the scaler variance applies as-is."""
    _write_standard_scaler(tmp_path / "scaler.json", [8.0, 12.0], [0.5, 3.0])
    assert not _log_variance_warnings(_run(conf))


def _square_transform_q(conf):
    for name, key in (("square", "y_processed"), ("square_target", "y_target_processed")):
        conf["postblocks"]["per_step"][name] = {
            "type": "square_transform",
            "args": {"variables": ["ERA5/prognostic/3d/Q"], "key": key},
        }


def test_sqrt_variance_weight_warns_without_physical_stats(conf, tmp_path):
    """A square_transformed variable without the sidecar is weighted by an estimate."""
    _square_transform_q(conf)
    _write_standard_scaler(tmp_path / "scaler.json", [3.0, 4.0], [0.25, 0.5])
    found = _log_variance_warnings(_run(conf))
    assert len(found) == 1 and found[0].where == "loss.args.var_weighting", found
    assert "ERA5/prognostic/3d/Q" in found[0].message and "square_transformed" in found[0].message
    assert "zero-inflated" not in found[0].message
    assert "variable_weights" in found[0].fix and "credit preprocess" in found[0].fix


def test_sqrt_variance_weight_flags_zero_inflated_fields(conf, tmp_path):
    """A sqrt-space spread larger than the mean marks the estimate as least reliable."""
    _square_transform_q(conf)
    _write_standard_scaler(tmp_path / "scaler.json", [0.01, 4.0], [0.25, 0.5])
    found = _log_variance_warnings(_run(conf))
    assert len(found) == 1 and "zero-inflated" in found[0].message, found


def test_sqrt_variance_weight_silent_with_exact_physical_stats(conf, tmp_path):
    _square_transform_q(conf)
    _write_standard_scaler(tmp_path / "scaler.json", [3.0, 4.0], [0.25, 0.5])
    _write_standard_scaler(tmp_path / "scaler_physical.json", [9.0, 16.0], [9.0, 32.0])
    assert not _log_variance_warnings(_run(conf)), _text(_run(conf), "warning")


def test_sqrt_variance_weight_skipped_without_square_transform(conf, tmp_path):
    """A sqrt-space loss scores in sqrt units, so the scaler variance applies as-is."""
    _write_standard_scaler(tmp_path / "scaler.json", [3.0, 4.0], [0.25, 0.5])
    assert not _log_variance_warnings(_run(conf))


# ===========================================================================
# Gradient clipping
# ===========================================================================


def test_dynamic_grad_clip_valid(conf):
    conf["trainer"]["grad_max_norm"] = "dynamic"
    conf["trainer"]["dynamic_grad_clip"] = {"factor": 3.0, "warmup_steps": 10}
    assert not {w for w in _wheres(_run(conf)) if "grad" in w}


def test_dynamic_grad_clip_bad_values(conf):
    conf["trainer"]["grad_max_norm"] = "dynamic"
    conf["trainer"]["dynamic_grad_clip"] = {"factor": 0.5}
    assert "trainer.dynamic_grad_clip" in _wheres(_run(conf))
    conf["trainer"]["dynamic_grad_clip"] = {"facter": 3.0}
    assert "trainer.dynamic_grad_clip" in _wheres(_run(conf))


def test_grad_max_norm_rejects_unknown_string(conf):
    conf["trainer"]["grad_max_norm"] = "adaptive"
    assert "trainer.grad_max_norm" in _wheres(_run(conf))


def test_dynamic_grad_clip_ignored_without_dynamic_warns(conf):
    conf["trainer"]["grad_max_norm"] = 1.0
    conf["trainer"]["dynamic_grad_clip"] = {"factor": 3.0}
    assert "trainer.dynamic_grad_clip" in _wheres(_run(conf), "warning")


# ---------------------------------------------------------------------------
# pbs.mem — config-derived memory estimate
# ---------------------------------------------------------------------------


def _mem_findings(conf):
    from credit.cli._check import _check_pbs

    rep = _Report("test.yml")
    _check_pbs(conf, rep)
    return [f for f in rep.findings if f.where == "pbs.mem"]


def _big_conf(tmp_path, gib_per_channel, **pbs):
    """_base_conf (13 channels per sample) on a grid where one float32 channel is *gib_per_channel* GiB."""
    conf = _base_conf(tmp_path)
    conf["model"]["image_height"] = 1
    conf["model"]["image_width"] = int(gib_per_channel * 2**28)
    conf["trainer"].update(thread_workers=0, valid_thread_workers=0)
    conf["pbs"] = {"project": "X", "job_name": "j", "walltime": "01:00:00", "ngpus": 4, **pbs}
    return conf


def test_mem_gb_parses_pbs_units():
    from credit.cli._check import _mem_gb

    assert [_mem_gb(v) for v in ("480GB", "1tb", "512mb", " 64 gb ")] == [480, 1024, 0.5, 64]
    assert _mem_gb("auto") is None and _mem_gb(None) is None


def test_pbs_mem_auto_reports_the_request(tmp_path):
    (finding,) = _mem_findings(_big_conf(tmp_path, 0.01, queue="main", mem="auto"))
    assert finding.severity == "info"
    assert "will request 480GB per node for training" in finding.message
    assert "--gpus" in finding.message


def test_request_below_estimate_warns(tmp_path):
    # (2 loaders x 13 GiB + 4) x 4 GPUs x 1.3 = 156 GB: over 64GB, under a Casper node.
    (finding,) = _mem_findings(_big_conf(tmp_path, 1.0, queue="casper", gpu_type="a100_80gb", mem="64GB"))
    assert finding.severity == "warning" and "pbs.mem 64GB is below the estimated" in finding.message
    assert "mem: auto" in finding.fix
    assert _mem_findings(_big_conf(tmp_path, 1.0, queue="casper", gpu_type="a100_80gb", mem="256GB")) == []
    # unset mem is compared with the site default: 64GB for one Casper GPU vs (26 x 3 + 4) x 1.3 = 107 GB
    (finding,) = _mem_findings(_big_conf(tmp_path, 3.0, queue="casper", gpu_type="a100_80gb", ngpus=1))
    assert "pbs.mem is unset, so `credit submit` requests 64GB" in finding.message


def test_estimate_over_a_node_warns_once(tmp_path):
    (finding,) = _mem_findings(_big_conf(tmp_path, 20.0, queue="main", mem="480GB"))
    assert "more than one derecho node offers" in finding.message
    info, warning = _mem_findings(_big_conf(tmp_path, 20.0, queue="casper", mem="auto"))
    assert "will request 704GB" in info.message
    assert "pbs.gpu_type" in warning.fix


def test_unknown_cluster_still_reports_memory(tmp_path):
    (finding,) = _mem_findings(_big_conf(tmp_path, 0.01, mem="auto"))  # no queue
    assert finding.severity == "info"
    assert "on Casper" in finding.message and "on Derecho" in finding.message
    (finding,) = _mem_findings(_big_conf(tmp_path, 0.01, queue="gpudev", mem="100GB"))  # both clusters
    assert "was not compared" in finding.message


# ---------------------------------------------------------------------------
# padding_conf: refresh_lon_halo and the pole flip (PR #581)
# ---------------------------------------------------------------------------

_U, _V = "ERA5/prognostic/3d/T", "ERA5/prognostic/3d/Q"  # stand-ins for u/v in the base config


def _pad(conf, **pad):
    conf["model"]["padding_conf"] = {"activate": True, "mode": "earth", "pad_lat": [0, 0], "pad_lon": [32, 32], **pad}
    return conf


def _pad_findings(rep, severity="error"):
    return [f for f in rep.findings if f.severity == severity and f.where.startswith("model.padding_conf")]


def test_padding_refresh_lon_halo_valid(conf):
    rep = _run(_pad(conf, refresh_lon_halo=True))
    assert not _pad_findings(rep)


def test_padding_refresh_lon_halo_needs_wxformer(conf):
    conf["model"]["type"] = "fuxi"
    rep = _run(_pad(conf, refresh_lon_halo=True))
    assert any("only implemented by WXFormer" in f.message for f in _pad_findings(rep))


def test_padding_refresh_lon_halo_geometry(conf):
    msgs = lambda r: "\n".join(f.message for f in _pad_findings(r))  # noqa: E731
    assert "symmetric pad_lon" in msgs(_run(_pad(copy.deepcopy(conf), refresh_lon_halo=True, pad_lon=[16, 32])))
    assert "divide by 16" in msgs(_run(_pad(copy.deepcopy(conf), refresh_lon_halo=True, pad_lon=[8, 8])))
    assert "mode: earth" in msgs(_run(_pad(copy.deepcopy(conf), refresh_lon_halo=True, mode="mirror")))


def test_padding_refresh_lon_halo_omitted_pad_lon_uses_the_default(conf):
    """No pad_lon: TensorPadding pads 40 columns, which the default strides (x32) cannot refresh. This used to pass."""
    _pad(conf, refresh_lon_halo=True)
    del conf["model"]["padding_conf"]["pad_lon"]
    msgs = [f.message for f in _pad_findings(_run(conf))]
    assert any("pad_lon (40)" in m and "TensorPadding's default [40, 40]" in m for m in msgs), msgs


def test_padding_pole_flip_vars(conf):
    rep = _run(_pad(conf, pole_flip_vars=[_U, "ERA5/prognostic/3d/W"], pole_flip_offsets=0))
    msgs = [f.message for f in _pad_findings(rep)]
    assert any("'ERA5/prognostic/3d/W' is not a model input variable" in m for m in msgs)
    assert not any(_U in m for m in msgs)


def test_padding_pole_flip_auto_needs_input_scaler(conf):
    rep = _run(_pad(conf, pole_flip_vars=[_U, _V]))  # base config scales only the output (inverse_transform)
    assert any("bridgescaler_transform" in f.message for f in _pad_findings(rep))
    conf["preblocks"]["per_step"]["scale"] = {
        "type": "bridgescaler_transform",
        "args": {"scaler_path": conf["loss"]["args"]["scaler_path"], "variables": []},
    }
    rep = _run(conf)
    assert not any("bridgescaler_transform" in f.message for f in _pad_findings(rep))


# ===========================================================================
# Shipped example configs
# ===========================================================================

_EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "config" / "gen_2" / "examples"


@pytest.mark.parametrize(
    "example",
    [
        "weatherbench2_era5_wxformer.yml",
        "weatherbench2_era5_wxformer_tiny.yml",
    ],
)
def test_example_config_has_no_errors(example):
    """Example configs the docs point users at must pass ``credit check``.

    Warnings are allowed: off-cluster, the /glade save_loc and scaler paths don't exist.
    """
    with open(_EXAMPLES_DIR / example) as f:
        conf = yaml.safe_load(f)
    rep = _run(conf)
    assert _wheres(rep) == set(), _text(rep)


# ---------------------------------------------------------------------------
# trainer.sn_guard (spectral-norm guard, #576)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, True, False, {}, {"min_norm": 0.25, "warn_every": 10}])
def test_sn_guard_valid(conf, value):
    conf["trainer"]["sn_guard"] = value
    assert "trainer.sn_guard" not in _wheres(_run(conf))


def test_sn_guard_typo_and_bad_values(conf):
    conf["trainer"]["sn_guard"] = {"min_nrom": 0.3, "warn_every": 0}
    rep = _run(conf)
    msgs = [f.message for f in rep.findings if f.where == "trainer.sn_guard" and f.severity == "error"]
    assert any("unknown key 'min_nrom'" in m and "did you mean 'min_norm'" in m for m in msgs)
    assert any("'warn_every' must be an integer >= 1" in m for m in msgs)

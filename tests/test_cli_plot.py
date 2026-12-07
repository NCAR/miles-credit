"""Tests for credit plot: _build_channel_map, the --denorm paths (inverse scaler or era5_normalizer), and _plot.

All tests run on CPU with no real data files; the bridgescaler and mean/std files are synthesized in tmp_path.
"""

import math

import pytest
import torch


# ---------------------------------------------------------------------------
# Minimal config fixture
# ---------------------------------------------------------------------------


def _make_conf(vars_3d=None, vars_2d=None, diag_2d=None, n_levels=3):
    levels = list(range(n_levels))
    return {
        "data": {
            "source": {
                "ERA5": {
                    "level_coord": "level",
                    "levels": levels,
                    "variables": {
                        "prognostic": {
                            "vars_3D": vars_3d or [],
                            "vars_2D": vars_2d or [],
                        },
                        "diagnostic": {
                            "vars_2D": diag_2d or [],
                        },
                    },
                }
            },
        },
    }


# ---------------------------------------------------------------------------
# _build_channel_map
# ---------------------------------------------------------------------------


class TestBuildChannelMap:
    def test_only_2d_variables(self):
        from credit.cli import _build_channel_map

        conf = _make_conf(vars_2d=["SP", "VAR_2T"], n_levels=3)
        cm = _build_channel_map(conf)
        assert cm == {"SP": [0], "VAR_2T": [1]}

    def test_only_3d_variables(self):
        from credit.cli import _build_channel_map

        conf = _make_conf(vars_3d=["U", "V"], n_levels=4)
        cm = _build_channel_map(conf)
        # U occupies indices 0-3, V occupies 4-7
        assert cm["U"] == [0, 1, 2, 3]
        assert cm["V"] == [4, 5, 6, 7]

    def test_3d_then_2d_ordering(self):
        from credit.cli import _build_channel_map

        conf = _make_conf(vars_3d=["T"], vars_2d=["SP"], n_levels=2)
        cm = _build_channel_map(conf)
        # T: channels 0-1, SP: channel 2
        assert cm["T"] == [0, 1]
        assert cm["SP"] == [2]

    def test_diagnostic_appended_after_prognostic(self):
        from credit.cli import _build_channel_map

        conf = _make_conf(vars_3d=["T"], vars_2d=["SP"], diag_2d=["precip"], n_levels=2)
        cm = _build_channel_map(conf)
        assert cm["T"] == [0, 1]
        assert cm["SP"] == [2]
        assert cm["precip"] == [3]

    def test_total_channel_count(self):
        from credit.cli import _build_channel_map

        conf = _make_conf(vars_3d=["U", "V"], vars_2d=["SP", "VAR_2T"], diag_2d=["precip", "evap"], n_levels=5)
        cm = _build_channel_map(conf)
        all_channels = sorted(c for chans in cm.values() for c in chans)
        # 2 × 5 = 10 for 3D, 2 × 1 = 2 for prog 2D, 2 × 1 = 2 diag → 14 total
        assert all_channels == list(range(14))

    def test_empty_config(self):
        from credit.cli import _build_channel_map

        conf = _make_conf()
        cm = _build_channel_map(conf)
        assert cm == {}


# ---------------------------------------------------------------------------
# --denorm: postblock-based denormalisation
# ---------------------------------------------------------------------------

T_KEY = "ERA5/prognostic/3d/T"
SP_KEY = "ERA5/prognostic/2d/SP"
MEAN_T, VAR_T = [250.0, 260.0, 270.0], [4.0, 4.0, 4.0]
MEAN_SP, VAR_SP = [101325.0], [4.0e6]


def _make_scaler(tmp_path):
    from bridgescaler import save_scaler_dict
    from bridgescaler.distributed_tensor import DStandardScalerTensor

    scalers = {}
    for key, mean, var in ((T_KEY, MEAN_T, VAR_T), (SP_KEY, MEAN_SP, VAR_SP)):
        s = DStandardScalerTensor(channels_last=False)
        s.mean_x_ = torch.tensor(mean)
        s.var_x_ = torch.tensor(var)
        s.x_columns_ = list(range(len(mean)))
        s.n_ = 100
        s._fit = True
        scalers[key] = s
    path = str(tmp_path / "scaler.json")
    save_scaler_dict({"target": {"ERA5": scalers}}, path)
    return path


def _denorm_conf(scaler_path):
    return {
        "postblocks": {
            "per_step": {
                "reconstruct": {"type": "reconstruct", "args": {"detach": False}},
                "scaler": {
                    "type": "bridgescaler_transform",
                    "args": {"scaler_path": scaler_path, "variables": [], "method": "inverse_transform"},
                },
                # physics fixer: must be skipped (its args would not even construct)
                "fixer": {"type": "global_mass_fixer", "args": {"bogus": True}},
                # target twin: must be skipped
                "reconstruct_target": {"type": "reconstruct", "args": {"in_key": "y", "out_key": "y_target_processed"}},
                "scaler_target": {
                    "type": "bridgescaler_transform",
                    "args": {"scaler_path": scaler_path, "variables": [], "key": "y_target_processed"},
                },
            }
        }
    }


@pytest.fixture
def metadata():
    return {
        "target": {
            "_channel_map": {
                T_KEY: {"slice": slice(0, 3), "orig_shape": (3, 1)},
                SP_KEY: {"slice": slice(3, 4), "orig_shape": (1, 1)},
            }
        }
    }


def _build_chain(conf):
    from credit.cli import _denorm_block_confs
    from credit.postblock import _build_postblock_section

    return _build_postblock_section(_denorm_block_confs(conf))


class TestDenormBlockConfs:
    def test_keeps_only_prediction_side_unit_blocks(self, tmp_path):
        from credit.cli import _denorm_block_confs

        blocks = _denorm_block_confs(_denorm_conf(_make_scaler(tmp_path)))
        assert list(blocks) == ["reconstruct", "scaler"]

    def test_no_inverse_scaler_raises_with_fix(self):
        from credit.cli import _denorm_block_confs

        conf = {"postblocks": {"per_step": {"reconstruct": {"type": "reconstruct"}}}}
        with pytest.raises(ValueError, match="bridgescaler_transform") as exc:
            _denorm_block_confs(conf)
        assert "era5_normalizer" in str(exc.value) and "training chain" in str(exc.value)

    def test_forward_only_scaler_is_not_an_inverse(self, tmp_path):
        from credit.cli import _denorm_block_confs

        conf = _denorm_conf(_make_scaler(tmp_path))
        conf["postblocks"]["per_step"]["scaler"]["args"]["method"] = "transform"
        with pytest.raises(ValueError):
            _denorm_block_confs(conf)

    def test_target_twin_reconstruct_with_default_out_key_is_dropped(self, tmp_path):
        from credit.cli import _denorm_block_confs

        conf = _denorm_conf(_make_scaler(tmp_path))
        conf["postblocks"]["per_step"]["reconstruct_target"] = {"type": "reconstruct", "args": {"in_key": "y"}}
        assert list(_denorm_block_confs(conf)) == ["reconstruct", "scaler"]

    def test_missing_postblocks_raises(self):
        from credit.cli import _denorm_block_confs

        with pytest.raises(ValueError):
            _denorm_block_confs({})


class TestDenormalize:
    def test_inverse_scales_to_physical_units(self, tmp_path, metadata):
        from credit.cli import _denormalize

        chain = _build_chain(_denorm_conf(_make_scaler(tmp_path)))
        # Flat model-space tensor (B=1, C=4, H=2, W=3): all zeros -> physical value == mean
        out = _denormalize(chain, metadata, torch.zeros(1, 4, 2, 3))
        assert out[T_KEY].shape == (1, 3, 1, 2, 3)
        for lev, mean in enumerate(MEAN_T):
            assert torch.allclose(out[T_KEY][0, lev, 0], torch.full((2, 3), mean))
        assert torch.allclose(out[SP_KEY][0, 0, 0], torch.full((2, 3), MEAN_SP[0]))

    def test_unit_normalised_value_scales_by_std(self, tmp_path, metadata):
        from credit.cli import _denormalize

        chain = _build_chain(_denorm_conf(_make_scaler(tmp_path)))
        out = _denormalize(chain, metadata, torch.ones(1, 4, 2, 3))
        assert torch.allclose(out[T_KEY][0, 0, 0], torch.full((2, 3), MEAN_T[0] + 2.0))  # std = sqrt(4)
        assert torch.allclose(out[SP_KEY][0, 0, 0], torch.full((2, 3), MEAN_SP[0] + 2000.0))  # std = sqrt(4e6)

    def test_accepts_5d_model_output_with_singleton_time(self, tmp_path, metadata):
        from credit.cli import _denormalize

        chain = _build_chain(_denorm_conf(_make_scaler(tmp_path)))
        out = _denormalize(chain, metadata, torch.zeros(1, 4, 1, 2, 3))
        assert out[SP_KEY].shape == (1, 1, 1, 2, 3)


class TestDenormalizeTransforms:
    """exp_transform / square_transform run after the inverse scaler, as in training."""

    TP_KEY = "ERA5/diagnostic/2d/TP"

    def _setup(self, tmp_path, transform_type):
        from bridgescaler import save_scaler_dict
        from bridgescaler.distributed_tensor import DStandardScalerTensor

        s = DStandardScalerTensor(channels_last=False)
        s.mean_x_ = torch.zeros(1)
        s.var_x_ = torch.ones(1)
        s.x_columns_ = [0]
        s.n_ = 100
        s._fit = True
        path = str(tmp_path / "tp_scaler.json")
        save_scaler_dict({"target": {"ERA5": {self.TP_KEY: s}}}, path)
        conf = {
            "postblocks": {
                "per_step": {
                    "reconstruct": {"type": "reconstruct"},
                    "scaler": {
                        "type": "bridgescaler_transform",
                        "args": {"scaler_path": path, "variables": [], "method": "inverse_transform"},
                    },
                    "unit": {"type": transform_type, "args": {"variables": [self.TP_KEY]}},
                }
            }
        }
        metadata = {"target": {"_channel_map": {self.TP_KEY: {"slice": slice(0, 1), "orig_shape": (1, 1)}}}}
        return _build_chain(conf), metadata

    def test_exp_transform_is_applied(self, tmp_path):
        from credit.cli import _denormalize

        chain, metadata = self._setup(tmp_path, "exp_transform")
        y = torch.full((1, 1, 2, 2), 2.0)
        out = _denormalize(chain, metadata, y)[self.TP_KEY]
        # ExpTransform inverts y = log(x + eps) - log(eps):  x = eps * exp(y) - eps
        assert torch.allclose(out, torch.full_like(out, 1e-8 * math.exp(2.0) - 1e-8))

    def test_square_transform_is_applied(self, tmp_path):
        from credit.cli import _denormalize

        chain, metadata = self._setup(tmp_path, "square_transform")
        out = _denormalize(chain, metadata, torch.full((1, 1, 2, 2), 3.0))[self.TP_KEY]
        assert torch.allclose(out, torch.full_like(out, 9.0))


# ---------------------------------------------------------------------------
# era5_normalizer (mean/std NetCDF) configs
# ---------------------------------------------------------------------------


def _make_mean_std(tmp_path):
    import numpy as np
    import xarray as xr

    std_t = [math.sqrt(v) for v in VAR_T]
    mean = xr.Dataset({"T": ("level", np.array(MEAN_T)), "SP": ((), MEAN_SP[0])})
    std = xr.Dataset({"T": ("level", np.array(std_t)), "SP": ((), math.sqrt(VAR_SP[0]))})
    mean_path, std_path = str(tmp_path / "mean.nc"), str(tmp_path / "std.nc")
    mean.to_netcdf(mean_path)
    std.to_netcdf(std_path)
    return mean_path, std_path


def _normalizer_conf(tmp_path, postblocks=None):
    mean_path, std_path = _make_mean_std(tmp_path)
    return {
        "preblocks": {
            "per_step": {
                "norm": {"type": "era5_normalizer", "args": {"mean_path": mean_path, "std_path": std_path}},
                "concat": {"type": "concat"},
            }
        },
        "postblocks": postblocks or {},
    }


class TestEra5NormalizerRoute:
    def test_block_confs_fall_back_to_default_reconstruct(self, tmp_path):
        from credit.cli import _denorm_block_confs

        assert _denorm_block_confs(_normalizer_conf(tmp_path)) == {"reconstruct": {"type": "reconstruct"}}

    def test_block_confs_keep_configured_reconstruct_only(self, tmp_path):
        from credit.cli import _denorm_block_confs

        postblocks = {"per_step": {"rec": {"type": "reconstruct", "args": {"detach": False}}}}
        assert list(_denorm_block_confs(_normalizer_conf(tmp_path, postblocks))) == ["rec"]

    def test_inverse_scaler_takes_precedence(self, tmp_path):
        from credit.cli import _build_denorm_chain

        conf = _normalizer_conf(tmp_path, _denorm_conf(_make_scaler(tmp_path))["postblocks"])
        assert len(_build_denorm_chain(conf)) == 2  # reconstruct + scaler, no mean/std step

    def test_inverts_mean_std_to_physical_units(self, tmp_path, metadata):
        from credit.cli import _build_denorm_chain, _denormalize

        chain = _build_denorm_chain(_normalizer_conf(tmp_path))
        out = _denormalize(chain, metadata, torch.ones(1, 4, 2, 3))
        for lev, mean in enumerate(MEAN_T):
            assert torch.allclose(out[T_KEY][0, lev, 0], torch.full((2, 3), mean + 2.0))  # std = sqrt(4)
        assert torch.allclose(out[SP_KEY][0, 0, 0], torch.full((2, 3), MEAN_SP[0] + 2000.0))

    def test_round_trips_the_preblock(self, tmp_path):
        from credit.preblock.norm import ERA5Normalizer

        mean_path, std_path = _make_mean_std(tmp_path)
        norm = ERA5Normalizer(mean_path, std_path)
        x = torch.randn(2, 3, 1, 4, 5) * 10 + 260
        assert torch.allclose(norm.denormalize_tensor(T_KEY, norm._normalize_tensor(T_KEY, x)), x, atol=1e-4)
        unknown = torch.randn(1, 1, 1, 2, 2)
        assert norm.denormalize_tensor("ERA5/prognostic/2d/NOT_IN_FILE", unknown) is unknown


# ---------------------------------------------------------------------------
# _plot end to end (checkpoint, model and dataset stubbed; no cartopy downloads)
# ---------------------------------------------------------------------------

H, W = 4, 8


@pytest.fixture
def plot_env(tmp_path, monkeypatch, metadata):
    """Stub model/dataset/preblocks so ``_plot`` runs one tiny forward pass on CPU.

    The model is the identity, the input is all ones and the truth all zeros, so in physical units
    the prediction is mean + std and the truth is the mean.
    """
    import sys

    import credit.models
    import credit.preblock
    from credit.datasets.gen_2 import multi_source

    for mod in ("cartopy", "cartopy.crs", "cartopy.feature"):
        monkeypatch.setitem(sys.modules, mod, None)  # force the plain matplotlib branch

    class _Identity(torch.nn.Module):
        def forward(self, x):
            return x

    class _Dataset:
        datetimes = ["2020-01-01T00"]

        def __init__(self, *args, **kwargs):
            pass

        def __getitem__(self, idx):
            return {"dummy": torch.zeros(1)}

    batch = {"x": torch.ones(1, 4, 1, H, W), "y": torch.zeros(1, 4, 1, H, W), "metadata": metadata}
    monkeypatch.setattr(credit.models, "load_model", lambda conf, load_weights=False: _Identity())
    monkeypatch.setattr(multi_source, "MultiSourceDataset", _Dataset)
    monkeypatch.setattr(credit.preblock, "build_preblocks", lambda conf: {})
    monkeypatch.setattr(credit.preblock, "apply_preblocks", lambda blocks, b, device=None: dict(batch))

    torch.save({"model_state_dict": {}, "epoch": 3}, tmp_path / "checkpoint.pt")
    return tmp_path


def _run_plot(tmp_path, conf, fields, denorm, level=0):
    import argparse

    import yaml

    from credit.cli import _plot

    conf = {**_make_conf(vars_3d=["T"], vars_2d=["SP"]), "save_loc": str(tmp_path), **conf}
    cfg = tmp_path / "plot.yml"
    cfg.write_text(yaml.safe_dump(conf))
    args = argparse.Namespace(
        config=str(cfg),
        denorm=denorm,
        checkpoint=None,
        output_dir=str(tmp_path / "plots"),
        sample_date=None,
        field=fields,
        level=level,
    )
    _plot(args)
    return sorted(p.name for p in (tmp_path / "plots").iterdir())


def _plot_module():
    """``credit.cli._plot`` the module; the attribute ``credit.cli._plot`` is the ``_plot`` function."""
    import sys

    import credit.cli  # noqa: F401  (ensures the submodule is imported)

    return sys.modules["credit.cli._plot"]


class TestPlotEndToEnd:
    def test_normalised(self, plot_env):
        assert _run_plot(plot_env, {}, ["T", "SP"], denorm=False, level=2) == ["SP_lev00.png", "T_lev02.png"]

    def test_denorm_with_inverse_scaler(self, plot_env, monkeypatch):
        plot_mod = _plot_module()

        seen = {}
        real = plot_mod._denormalize

        def _spy(chain, metadata, tensor):
            out = real(chain, metadata, tensor)
            seen.setdefault("pred" if tensor.max() > 0 else "truth", out)
            return out

        monkeypatch.setattr(plot_mod, "_denormalize", _spy)
        conf = _denorm_conf(_make_scaler(plot_env))
        assert _run_plot(plot_env, conf, ["T", SP_KEY], denorm=True) == [
            "ERA5_prognostic_2d_SP_lev00.png",
            "T_lev00.png",
        ]
        assert torch.allclose(seen["truth"][SP_KEY], torch.full_like(seen["truth"][SP_KEY], MEAN_SP[0]))
        assert torch.allclose(seen["pred"][SP_KEY], torch.full_like(seen["pred"][SP_KEY], MEAN_SP[0] + 2000.0))

    def test_denorm_with_era5_normalizer(self, plot_env):
        assert _run_plot(plot_env, _normalizer_conf(plot_env), ["SP"], denorm=True) == ["SP_lev00.png"]

    def test_level_is_clamped_to_the_variable(self, plot_env):
        assert _run_plot(plot_env, _normalizer_conf(plot_env), ["T"], denorm=True, level=99) == ["T_lev02.png"]

    @pytest.mark.parametrize("denorm", [False, True])
    def test_missing_field_is_reported(self, plot_env, capsys, denorm):
        conf = _normalizer_conf(plot_env) if denorm else {}
        assert _run_plot(plot_env, conf, ["NOPE", "SP"], denorm=denorm) == ["SP_lev00.png"]
        assert "Field 'NOPE' not found. Available: SP, T" in capsys.readouterr().err

    def test_ambiguous_field_is_reported(self, plot_env, monkeypatch, capsys):
        plot_mod = _plot_module()

        other = "OTHER/prognostic/2d/SP"
        real = plot_mod._denormalize

        def _two_sources(chain, metadata, tensor):
            out = real(chain, metadata, tensor)
            return {**out, other: out[SP_KEY]}

        monkeypatch.setattr(plot_mod, "_denormalize", _two_sources)
        assert _run_plot(plot_env, _normalizer_conf(plot_env), ["SP", "T"], denorm=True) == ["T_lev00.png"]
        err = capsys.readouterr().err
        assert "ambiguous" in err and other in err and SP_KEY in err


class TestPlotFailFast:
    def test_exits_before_loading_model_when_no_inverse_scaler(self, tmp_path, capsys):
        import argparse

        import yaml

        from credit.cli import _plot

        cfg = tmp_path / "c.yml"
        cfg.write_text(yaml.safe_dump({"save_loc": str(tmp_path), "postblocks": {"per_step": {}}}))
        args = argparse.Namespace(config=str(cfg), denorm=True, checkpoint=None, output_dir=None)
        with pytest.raises(SystemExit) as exc:
            _plot(args)
        assert exc.value.code == 1
        assert "inverse scaler" in capsys.readouterr().err

    def test_missing_mean_std_file_exits_cleanly(self, tmp_path, capsys):
        import argparse

        import yaml

        from credit.cli import _plot

        conf = _normalizer_conf(tmp_path)
        conf["preblocks"]["per_step"]["norm"]["args"]["mean_path"] = str(tmp_path / "missing.nc")
        cfg = tmp_path / "c.yml"
        cfg.write_text(yaml.safe_dump({"save_loc": str(tmp_path), **conf}))
        args = argparse.Namespace(config=str(cfg), denorm=True, checkpoint=None, output_dir=None)
        with pytest.raises(SystemExit) as exc:
            _plot(args)
        assert exc.value.code == 1
        assert "\n--denorm: [Errno 2] No such file" in capsys.readouterr().err


class TestResolveField:
    KEYS = [T_KEY, SP_KEY, "ERA5/diagnostic/2d/TP"]

    def test_short_name(self):
        from credit.cli import _resolve_field

        assert _resolve_field("SP", self.KEYS) == SP_KEY

    def test_full_key(self):
        from credit.cli import _resolve_field

        assert _resolve_field(T_KEY, self.KEYS) == T_KEY

    def test_ambiguous_short_name_raises(self):
        from credit.cli import _resolve_field

        with pytest.raises(ValueError, match="ambiguous"):
            _resolve_field("SP", [SP_KEY, "OTHER/prognostic/2d/SP"])

    def test_unknown_returns_none(self):
        from credit.cli import _resolve_field

        assert _resolve_field("NOPE", self.KEYS) is None

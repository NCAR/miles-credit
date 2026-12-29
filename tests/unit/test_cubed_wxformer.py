"""Tests for the cubed-sphere WXFormer.

These are self-contained: they synthesize a small SE permutation index for a
"full" cube (every cell is a node) at a couple of resolutions, so they exercise
the grid-agnostic geometry inference without needing the ne120 static files.
"""

import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from credit.models.wxformer.cubed_wxformer import (
    NFACE,
    CubedWXFormer,
)
from credit.models.wxformer.halo import HaloExchange
from tests.unit.test_cube_sphere_seam import _grid, _scrip_path
from tests import REPO_ROOT


def _write_full_cube_index(tmp_path, edge):
    """SE index for a fully-populated cube of the given edge length."""
    se_index = np.arange(NFACE * edge * edge, dtype=np.int64)
    path = tmp_path / f"se_index_e{edge}.npy"
    np.save(path, se_index)
    return path, len(se_index)


def _make_model(se_index_path, **overrides):
    kwargs = dict(
        se_index_path=str(se_index_path),
        channels=2,
        levels=3,
        surface_channels=4,
        input_only_channels=5,  # keep C_out <= C_in for the residual
        output_only_channels=1,
        frames=1,
        dim=(8, 16, 32, 64),
        depth=(1, 1, 1, 1),
        dim_head=8,
        face_attn_heads=2,
        global_window_size=(6, 6, 6, 6),
        local_window_size=12,
        cross_embed_strides=(2, 2, 2, 2),
        adjacency_path="/does/not/exist.npz",  # disable halo/edge attention
    )
    kwargs.update(overrides)
    return CubedWXFormer(**kwargs)


@pytest.mark.parametrize("edge", [30, 50])
def test_geometry_inferred_from_index(tmp_path, edge):
    """Face edge, padded size and crop offset derive from the index + config."""
    si, _ = _write_full_cube_index(tmp_path, edge)
    model = _make_model(si)

    assert model.nface_edge == edge
    assert model.cube_flat == NFACE * edge * edge
    assert model.total_stride == 16

    # padded size is the smallest multiple of total_stride * lcm(windows) >= edge
    unit = 16 * math.lcm(12, 6)
    assert model.padded_size == math.ceil(edge / unit) * unit
    assert model.padded_size % model.total_stride == 0
    # no halo file -> no offset
    assert model.crop_off == 0


@pytest.mark.parametrize("edge", [30, 50])
def test_forward_shape_roundtrips(tmp_path, edge):
    """Output returns to the SE grid with the output channel count."""
    si, ncol = _write_full_cube_index(tmp_path, edge)
    model = _make_model(si)
    c_in = 2 * 3 + 4 + 5
    c_out = 2 * 3 + 4 + 1

    x = torch.randn(1, c_in, 1, ncol)
    y = model(x)
    assert tuple(y.shape) == (1, c_out, 1, ncol)


def test_use_column_attn_false_has_no_column_modules(tmp_path):
    """Default (use_column_attn=False) builds no column-attention submodules."""
    si, _ = _write_full_cube_index(tmp_path, 50)
    model = _make_model(si)

    assert model.use_column_attn is False
    assert model.level_embedding is None
    assert model.col_attn is None
    assert model.spectral_bottleneck is None
    assert model.dec_col_attn is None


@pytest.mark.parametrize("decoder_col_attn", [False, True])
def test_use_column_attn_true_forward_shape_roundtrips(tmp_path, decoder_col_attn):
    """use_column_attn=True builds the column-attention submodules and still
    round-trips to the SE grid with the output channel count."""
    edge = 50
    si, ncol = _write_full_cube_index(tmp_path, edge)
    model = _make_model(
        si,
        use_column_attn=True,
        col_attn_heads=2,
        col_attn_stride=1,
        decoder_col_attn=decoder_col_attn,
        num_spectral_nodes=8,
    )

    assert model.use_column_attn is True
    assert model.level_embedding is not None
    assert model.col_attn is not None
    assert model.spectral_bottleneck is not None
    assert (model.dec_col_attn is not None) == decoder_col_attn

    c_in = 2 * 3 + 4 + 5
    c_out = 2 * 3 + 4 + 1
    x = torch.randn(1, c_in, 1, ncol)
    y = model(x)
    assert tuple(y.shape) == (1, c_out, 1, ncol)


def _expected_residual(x, c_prog, c_out, ncol):
    """Prognostic channels of the last input frame, zero-padded for any
    output-only (diagnostic) channels -- never copied from input-only fields."""
    return torch.cat([x[:, :c_prog, 0, :], torch.zeros(x.shape[0], c_out - c_prog, ncol)], dim=1)


def test_zero_init_head_gives_persistence(tmp_path):
    """Zero-init head => delta 0 => output equals the residual exactly: the
    prognostic part of the last input frame, with output-only (diagnostic)
    channels held at zero rather than copied from unrelated input-only fields.

    This also proves the final step is an unpad/crop, not an interpolation:
    a bilinear resize back to the face size would not reproduce the input.
    """
    si, ncol = _write_full_cube_index(tmp_path, 50)
    model = _make_model(si)
    model.eval()

    c_prog = 2 * 3 + 4  # channels * levels + surface_channels
    x = torch.randn(1, 2 * 3 + 4 + 5, 1, ncol)
    with torch.no_grad():
        y = model(x)

    expected = _expected_residual(x, c_prog, model.output_channels, ncol)
    assert torch.allclose(y[:, :, 0, :], expected, atol=0.0)


@pytest.mark.parametrize(
    "input_only_channels,output_only_channels",
    [
        (5, 1),  # output_only < input_only (Cout < Cin)
        (0, 5),  # no input-only channels at all
        (1, 8),  # output_only far exceeds input_only -> Cout > Cin
    ],
)
def test_zero_init_head_gives_persistence_various_channel_counts(tmp_path, input_only_channels, output_only_channels):
    """Same zero-residual behavior holds regardless of how input-only and
    output-only channel counts relate -- including Cout > Cin, which used to
    raise a shape error, and Cout > C_prognostic, which used to silently copy
    input-only (forcing/static) fields into the diagnostic residual."""
    si, ncol = _write_full_cube_index(tmp_path, 50)
    model = _make_model(si, input_only_channels=input_only_channels, output_only_channels=output_only_channels)
    model.eval()

    c_prog = 2 * 3 + 4
    x = torch.randn(1, c_prog + input_only_channels, 1, ncol)
    with torch.no_grad():
        y = model(x)

    assert tuple(y.shape) == (1, model.output_channels, 1, ncol)
    expected = _expected_residual(x, c_prog, model.output_channels, ncol)
    assert torch.allclose(y[:, :, 0, :], expected, atol=0.0)


def test_pad_crop_is_identity(tmp_path):
    """_crop_face exactly inverts _pad_face on the native face region."""
    si, _ = _write_full_cube_index(tmp_path, 50)
    model = _make_model(si)

    face = torch.randn(NFACE, 3, model.nface_edge, model.nface_edge)
    padded = model._pad_face(face)
    assert padded.shape[-1] == model.padded_size
    cropped = model._crop_face(padded)
    assert torch.equal(cropped, face)


def test_ne120_full_ghost_halo_map_uses_only_owned_cells():
    """The production ne120 halo map fills edges/corners from real SE-owned cells."""
    static_dir = Path(
        os.environ.get(
            "MESACLIP_STATIC",
            REPO_ROOT.parent / "credit-mesaclip" / "mesaclip" / "static",
        )
    )
    se_index_path = static_dir / "se_index_ne120.npy"
    adjacency_path = static_dir / "se_face_adjacency_ne120.npz"
    scrip_path = _scrip_path(120)
    if not se_index_path.exists() or not adjacency_path.exists() or not scrip_path.exists():
        pytest.skip("ne120 cubed-sphere static files or SCRIP grid file are not available")

    face_edge = 361
    padded_size = 384
    crop = 11
    halo = HaloExchange(
        adjacency_path=adjacency_path,
        se_index_path=se_index_path,
        scrip_path=scrip_path,
        padded_size=padded_size,
        crop_top=crop,
        crop_left=crop,
    )

    src = halo.source_flat_index.cpu().numpy()
    se_index = np.load(se_index_path).astype(np.int64)
    owned = np.zeros(NFACE * face_edge * face_edge, dtype=bool)
    owned[se_index] = True
    owned_cube = owned.reshape(NFACE, face_edge, face_edge)
    identity = np.arange(NFACE * face_edge * face_edge).reshape(NFACE, face_edge, face_edge)

    assert src.shape == (NFACE, padded_size, padded_size)
    assert owned[src].all()

    center = src[:, crop : crop + face_edge, crop : crop + face_edge]
    assert np.array_equal(center[owned_cube], identity[owned_cube])
    assert owned[center[~owned_cube]].all()

    assert owned[src[:, :crop, :crop]].all()
    assert owned[src[:, :crop, crop + face_edge :]].all()
    assert owned[src[:, crop + face_edge :, :crop]].all()
    assert owned[src[:, crop + face_edge :, crop + face_edge :]].all()


_SMALL_WINDOWS = dict(local_window_size=3, global_window_size=(3, 3, 3, 3), edge_attn_heads=2, tile_attn_heads=2)


@pytest.mark.parametrize("edge", [30, 50])
def test_linear_halo_runs_on_any_face_edge(tmp_path, edge):
    """Halo + edge/tile attention are not tied to ne120: a synthetic full cube
    of any edge length runs end to end with the linear (SCRIP-free) halo, and
    the adjacency file is auto-detected from the se_index file name."""
    si, ncol = _write_full_cube_index(tmp_path, edge)
    np.savez(tmp_path / f"se_face_adjacency_e{edge}.npz")
    model = _make_model(si, adjacency_path=None, halo_geometry="linear", **_SMALL_WINDOWS)

    assert model.halo_exchange is not None and model.halo_exchange.nface_edge == edge
    assert model.face_edge_attn is not None and model.cross_face_tile_attn is not None
    x = torch.randn(1, 2 * 3 + 4 + 5, 1, ncol)
    with torch.no_grad():
        y = model(x)
    assert tuple(y.shape) == (1, 2 * 3 + 4 + 1, 1, ncol)
    assert torch.isfinite(y).all()


def test_scrip_halo_model_runs_on_ne30(tmp_path):
    """Full model on the real ne30 grid with the SCRIP-geometry halo."""
    se_index_path, adjacency_path, scrip_path, edge = _grid(30, tmp_path)
    model = _make_model(se_index_path, adjacency_path=str(adjacency_path), scrip_path=str(scrip_path), **_SMALL_WINDOWS)
    model.eval()
    assert model.nface_edge == edge == 91
    assert model.halo_exchange is not None and model.halo_exchange.geometry == "scrip"

    ncol = model.se_index.numel()
    x = torch.randn(1, 2 * 3 + 4 + 5, 1, ncol)
    with torch.no_grad():
        y = model(x)
    assert tuple(y.shape) == (1, 2 * 3 + 4 + 1, 1, ncol)
    assert torch.isfinite(y).all()


def test_pre_seam_fix_checkpoint_loads_with_old_halo(tmp_path):
    """Checkpoints saved before the seam fix store a single (1, 1, p, p)
    native-window mask. They must still load (strict), and keep the old halo:
    the whole native window passes through, unowned seam cells included."""
    se_index_path, adjacency_path, scrip_path, edge = _grid(30, tmp_path)
    model = _make_model(se_index_path, adjacency_path=str(adjacency_path), scrip_path=str(scrip_path), **_SMALL_WINDOWS)
    halo = model.halo_exchange
    p, crop = halo.padded_size, halo.crop_top

    old_mask = torch.zeros(1, 1, p, p, dtype=torch.bool)
    old_mask[..., crop : crop + edge, crop : crop + edge] = True
    state = model.state_dict()
    state["halo_exchange.native_mask"] = old_mask

    restored = _make_model(
        se_index_path, adjacency_path=str(adjacency_path), scrip_path=str(scrip_path), **_SMALL_WINDOWS
    )
    restored.load_state_dict(state)
    assert tuple(restored.halo_exchange.native_mask.shape) == (1, NFACE, 1, p, p)

    # Constant field scattered onto owned nodes; unowned seam cells stay 0.
    cube = torch.zeros(NFACE * edge * edge)
    cube[torch.from_numpy(np.load(se_index_path).astype(np.int64))] = 1.0
    x6 = cube.reshape(NFACE, 1, edge, edge)
    with torch.no_grad():
        native = restored.halo_exchange(x6)[:, :, crop : crop + edge, crop : crop + edge]
        fixed = halo(x6)[:, :, crop : crop + edge, crop : crop + edge]
    torch.testing.assert_close(native, x6)  # old behavior: window passed through verbatim
    assert (x6 == 0).any() and not (fixed == 0).any()  # new halo fills the seam cells

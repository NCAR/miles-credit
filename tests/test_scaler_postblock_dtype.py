"""BridgeScalerTransform returns float32 for bfloat16/float16 input, whatever the bridgescaler version.

bridgescaler >= 0.9 casts its statistics to the input dtype, so without the upcast an inverse transform of bfloat16
model output (autocast) would give bfloat16 physical fields (~2 K resolution at 280 K).
"""

import pytest
import torch

pytest.importorskip("bridgescaler")

import credit.postblock.scaler as scaler_mod  # noqa: E402
from credit.postblock.scaler import BridgeScalerTransform  # noqa: E402

VAR = "ERA5/prognostic/3d/T"


def _write_scaler(path, mean=280.0, var=100.0):
    from bridgescaler import save_scaler_dict
    from bridgescaler.distributed_tensor import DStandardScalerTensor

    s = DStandardScalerTensor(channels_last=False)
    # float32 statistics, as in scaler files written by `credit preprocess` (older bridgescaler promotes with them)
    s.mean_x_ = torch.tensor([mean], dtype=torch.float32)
    s.var_x_ = torch.tensor([var], dtype=torch.float32)
    s.x_columns_ = [0]
    s.n_ = 10
    s._fit = True
    save_scaler_dict({"target": {"ERA5": {VAR: s}}}, str(path))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_inverse_transform_of_half_output_is_float32(tmp_path, dtype):
    _write_scaler(tmp_path / "scaler.json")
    block = BridgeScalerTransform(str(tmp_path / "scaler.json"), variables=[])
    x = torch.linspace(-2, 2, 16).reshape(1, 1, 1, 4, 4).to(dtype)
    out = block({"y_processed": {"ERA5": {VAR: x}}})["y_processed"]["ERA5"][VAR]
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, x.float() * 10.0 + 280.0, rtol=0, atol=1e-4)


def test_float32_and_float64_pass_through_unchanged(tmp_path):
    _write_scaler(tmp_path / "scaler.json")
    block = BridgeScalerTransform(str(tmp_path / "scaler.json"), variables=[])
    for dtype in (torch.float32, torch.float64):
        x = torch.zeros(1, 1, 1, 2, 2, dtype=dtype)
        out = block({"y_processed": {"ERA5": {VAR: x}}})["y_processed"]["ERA5"][VAR]
        assert out.dtype == dtype


def test_scaler_sees_float32_even_if_it_keeps_the_input_dtype(tmp_path, monkeypatch):
    """A scaler that returns the input dtype (bridgescaler >= 0.9) still yields float32 through the block."""
    _write_scaler(tmp_path / "scaler.json")
    seen = []

    def keep_dtype(tree, scalers, method, var_list=None):
        out = {}
        for src, d in tree.items():
            out[src] = {}
            for k, v in d.items():
                seen.append(v.dtype)
                out[src][k] = (v * 10.0 + 280.0).to(v.dtype)
        return out

    monkeypatch.setattr(scaler_mod, "scale_var_dict", keep_dtype)
    block = BridgeScalerTransform(str(tmp_path / "scaler.json"), variables=[])
    x = torch.ones(1, 1, 1, 2, 2, dtype=torch.bfloat16)
    out = block({"y_processed": {"ERA5": {VAR: x}}})["y_processed"]["ERA5"][VAR]
    assert seen == [torch.float32] and out.dtype == torch.float32

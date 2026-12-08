"""Device placement for nested preblock state dictionaries."""

from collections.abc import Mapping

import torch

from credit.preblock.base import BasePreblock


def _move_to_device(value, device):
    """Recursively move tensors while preserving nested container structure."""
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _move_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_to_device(item, device) for item in value)
    return value


def _auto_device() -> torch.device:
    """CUDA if usable, else MPS, else CPU (the same order as ``select_device``)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ToDevice(BasePreblock):
    """Move every tensor in a nested full state dictionary to a device.

    This preblock is useful before GPU-only or accelerator-aware preblocks. It
    recursively visits all dictionaries, lists, and tuples in the state and
    leaves non-tensor metadata unchanged. Tensors already on the requested
    device are returned without a copy by PyTorch.

    Config example::

        preblocks:
          per_step:
            to_device:
              type: to_device
              args:
                device: auto

    ``device`` may be ``"auto"`` (the default) or any value accepted by
    :class:`torch.device`, such as ``"cuda"``, ``"cuda:1"``, ``"mps"``, or
    ``"cpu"``. ``"auto"`` picks CUDA when it is usable, then MPS, then CPU, so
    one config works on GPU training nodes and on CPU-only nodes (for example
    ``credit preprocess`` on a login node, or a torch build too new for the
    node's NVIDIA driver). Unindexed ``"cuda"`` uses the process's current GPU,
    which the trainer sets per rank. Place this block before preblocks that
    perform tensor operations on the full nested state.
    """

    def __init__(self, device: str | torch.device = "auto"):
        super().__init__()
        if isinstance(device, str) and device.strip().lower() == "auto":
            device = _auto_device()
        try:
            self.device = torch.device(device)
        except (TypeError, RuntimeError) as exc:
            raise ValueError(f"ToDevice: invalid device {device!r}; use 'auto', 'cuda', 'mps', or 'cpu'.") from exc
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                f"ToDevice: device {device!r} was requested but CUDA is not available here (no GPU, or a torch "
                "build the NVIDIA driver does not support). Use device: auto to fall back to the CPU."
            )

    def forward(self, batch: dict) -> dict:
        return _move_to_device(batch, self.device)

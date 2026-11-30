import logging
import os

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class TensorPadding:
    def __init__(
        self,
        mode="earth",
        pad_lat=(40, 40),
        pad_lon=(40, 40),
        pole_flip_channels=None,
        pole_flip_offsets=None,
        **kwargs,
    ):
        """
        Initialize the TensorPadding class with the specified mode and padding sizes.

        Args:
            mode (str): The padding mode, either 'mirror' or 'earth'.
            pad_lat (list[int]): Padding sizes for the North-South (latitude) dimension [top, bottom].
            pad_lon (list[int]): Padding sizes for the West-East (longitude) dimension [left, right].
            pole_flip_channels (list[int], optional): 'earth' mode only. Channels (dim 1) that change sign when
                reflected across a pole: the eastward and northward components of vector fields (u, v, ...).
                The pole padding copies the rows nearest the pole with a 180-degree longitude shift; across the
                pole both components of a horizontal vector reverse, so without this the padded rows show the
                network winds pointing the wrong way. Default: none (the original behaviour).
            pole_flip_offsets (list[float], optional): one per ``pole_flip_channels`` entry. The flip is applied
                to the (usually normalized) model input, so for a standardized channel z = (x - mu) / sigma the
                physical reflection x -> -x is z -> -z - 2 mu / sigma: pass 2 mu / sigma here. Default: zeros
                (exact for channels with zero mean).
        """

        self.mode = mode
        self.pad_NS = pad_lat
        self.pad_WE = pad_lon
        self.pole_flip_channels = list(pole_flip_channels or [])
        offsets = [0.0] * len(self.pole_flip_channels) if pole_flip_offsets is None else list(pole_flip_offsets)
        if len(offsets) != len(self.pole_flip_channels):
            raise ValueError(
                f"pole_flip_offsets has {len(offsets)} entries for {len(self.pole_flip_channels)} pole_flip_channels"
            )
        if self.pole_flip_channels and mode != "earth":
            raise ValueError("pole_flip_channels needs mode='earth'")
        self.pole_flip_offsets = [float(v) for v in offsets]

    def _pole_flip(self, rows):
        """Negate the vector channels of the pole-padding rows ``rows`` (B, C, ...): z -> -z - offset."""
        if not self.pole_flip_channels:
            return rows
        sign = torch.ones(rows.shape[1], device=rows.device, dtype=rows.dtype)
        off = torch.zeros(rows.shape[1], device=rows.device, dtype=rows.dtype)
        idx = torch.as_tensor(self.pole_flip_channels, device=rows.device)
        sign[idx] = -1.0
        off[idx] = torch.as_tensor(self.pole_flip_offsets, device=rows.device, dtype=rows.dtype)
        shape = [1, rows.shape[1]] + [1] * (rows.dim() - 2)
        return rows * sign.view(shape) - off.view(shape)

    def pad(self, x):
        """
        Apply padding to the tensor based on the specified mode.

        Args:
            x (torch.Tensor): Input tensor of shape (batch, var, time, lat, lon).

        Returns:
            torch.Tensor: The padded tensor.
        """
        if self.mode == "mirror":
            return self._mirror_padding(x)
        elif self.mode == "earth":
            return self._earth_padding(x)

    def unpad(self, x):
        """
        Remove padding from the tensor based on the specified mode.

        Args:
            x (torch.Tensor): Padded tensor of shape (batch, var, time, lat, lon).

        Returns:
            torch.Tensor: The unpadded tensor.
        """
        if self.mode == "mirror":
            return self._mirror_unpad(x)
        elif self.mode == "earth":
            return self._earth_unpad(x)

    def _earth_padding(self, x):
        """
        Apply earth padding to the tensor (poles and circular padding).

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: The padded tensor.
        """
        if any(p > 0 for p in self.pad_NS):
            # 180-degree shift using half the longitude size
            shift_size = int(x.shape[-1] // 2)
            xroll = torch.roll(x, shifts=shift_size, dims=-1)
            # pad poles
            xroll_flip_top = self._pole_flip(torch.flip(xroll[..., : self.pad_NS[0], :], (-2,)))
            xroll_flip_bot = self._pole_flip(torch.flip(xroll[..., -self.pad_NS[1] :, :], (-2,)))
            x = torch.cat([xroll_flip_top, x, xroll_flip_bot], dim=-2)

        if any(p > 0 for p in self.pad_WE):
            x = F.pad(x, (self.pad_WE[0], self.pad_WE[1], 0, 0, 0, 0), mode="circular")

        return x

    def _earth_unpad(self, x):
        """
        Remove earth padding to restore the original tensor size.

        Args:
            x (torch.Tensor): Padded tensor.

        Returns:
            torch.Tensor: The unpadded tensor.
        """
        # unpad along latitude (north-south)
        if any(p > 0 for p in self.pad_NS):
            start_NS = self.pad_NS[0]
            end_NS = -self.pad_NS[1] if self.pad_NS[1] > 0 else None
            x = x[..., start_NS:end_NS, :]

        # unpad along longitude (west-east)
        if any(p > 0 for p in self.pad_WE):
            start_WE = self.pad_WE[0]
            end_WE = -self.pad_WE[1] if self.pad_WE[1] > 0 else None
            x = x[..., :, start_WE:end_WE]

        return x

    def _mirror_padding(self, x):
        """
        Apply mirror padding to the tensor.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: The padded tensor.
        """
        # pad along longitude (west-east)
        if any(p > 0 for p in self.pad_WE):
            pad_lon_left, pad_lon_right = self.pad_WE
            x = F.pad(x, pad=(self.pad_WE[0], self.pad_WE[1], 0, 0, 0, 0), mode="circular")

        # pad along latitude (north-south)
        if any(p > 0 for p in self.pad_NS):
            x = F.pad(x, pad=(0, 0, self.pad_NS[0], self.pad_NS[1], 0, 0), mode="reflect")

        return x

    def _mirror_unpad(self, x):
        """
        Remove mirror padding to restore the original tensor size.

        Args:
            x (torch.Tensor): Padded tensor.

        Returns:
            torch.Tensor: The unpadded tensor.
        """
        # unpad along latitude (north-south)
        if any(p > 0 for p in self.pad_NS):
            x = x[..., self.pad_NS[0] : -self.pad_NS[1], :]

        # unpad along longitude (west-east)
        if any(p > 0 for p in self.pad_WE):
            x = x[..., :, self.pad_WE[0] : -self.pad_WE[1]]

        return x


def _find_input_scaler_path(node):
    """First ``bridgescaler_transform`` preblock that scales the model input (method ``transform``)."""
    if isinstance(node, dict):
        if node.get("type") == "bridgescaler_transform":
            args = node.get("args") or {}
            data_types = args.get("data_types")
            if args.get("method", "transform") == "transform" and (data_types is None or "input" in data_types):
                return args.get("scaler_path")
        for value in node.values():
            found = _find_input_scaler_path(value)
            if found:
                return found
    return None


def resolve_pole_flip(conf):
    """Turn ``model.padding_conf.pole_flip_vars`` (variable keys) into ``pole_flip_channels`` / ``pole_flip_offsets``.

    Config (the model config names variables; the channel numbers follow from the data config)::

        padding_conf:
          activate: true
          mode: earth
          pad_lat: [119, 120]
          pad_lon: [144, 144]
          pole_flip_vars:                      # eastward and northward vector components
            - ERA5/prognostic/3d/u_component_of_wind
            - ERA5/prognostic/3d/v_component_of_wind
          pole_flip_offsets: auto              # default: 2 mu / sigma per level from the input scaler

    ``pole_flip_offsets`` may instead be a dict ``{var_key: number or per-level list}`` (missing keys mean 0), or 0
    for zero-mean channels. ``auto`` reads ``mean_x_`` / ``var_x_`` of each variable from the first
    ``bridgescaler_transform`` preblock that scales the input. The channel positions come from the run's
    ``channel_schema.yaml`` when ``save_loc`` has one, else from the data config (``ChannelSchema``).

    Modifies ``conf`` in place and returns it. Configs without ``pole_flip_vars`` are returned unchanged.
    """
    model_conf = conf.get("model") or {}
    pad = model_conf.get("padding_conf") or {}
    names = pad.get("pole_flip_vars")
    if not names:
        return conf
    if "pole_flip_channels" in pad:
        raise ValueError("padding_conf: give pole_flip_vars or pole_flip_channels, not both")
    import numpy as np

    from credit.datasets.gen_2.channel_utils import ChannelSchema, _layout_to_channel_map

    schema = ChannelSchema.load_or_from_config(conf)
    if schema is None:
        raise ValueError("padding_conf.pole_flip_vars needs a channel schema (channel_schema.yaml or the data config)")
    cmap = _layout_to_channel_map(schema.input_layout)
    offsets_conf = pad.get("pole_flip_offsets", "auto")
    scaler = None
    if offsets_conf == "auto":
        from bridgescaler import load_scaler_dict

        path = _find_input_scaler_path(conf.get("preblocks") or {})
        if path is None:
            raise ValueError("pole_flip_offsets: auto needs a bridgescaler_transform preblock that scales the input")
        scaler = load_scaler_dict(os.path.expandvars(path))
    channels, offsets = [], []
    for name in names:
        if name not in cmap:
            raise ValueError(f"pole_flip_vars: {name!r} is not a model input variable")
        sl = cmap[name]["slice"]
        n = sl.stop - sl.start
        if scaler is not None:
            src = name.split("/")[0]
            try:
                sc = scaler["input"][src][name]
            except KeyError as e:
                raise ValueError(f"pole_flip_offsets: auto: no input scaler for {name!r}") from e
            mu = np.asarray(sc.mean_x_, dtype=np.float64).ravel()
            sd = np.sqrt(np.asarray(sc.var_x_, dtype=np.float64).ravel())
            off = 2.0 * mu / sd
        elif isinstance(offsets_conf, dict):
            off = np.broadcast_to(np.asarray(offsets_conf.get(name, 0.0), dtype=np.float64).ravel(), (n,))
        else:
            off = np.full(n, float(offsets_conf or 0.0))
        if off.size != n:
            raise ValueError(f"pole_flip_offsets for {name!r}: {off.size} values for {n} channels")
        channels += list(range(sl.start, sl.stop))
        offsets += [float(v) for v in off]
    pad = dict(pad)
    pad.pop("pole_flip_vars")
    pad["pole_flip_channels"], pad["pole_flip_offsets"] = channels, offsets
    model_conf["padding_conf"] = pad
    logger.info("pole flip: %s -> channels %s..%s", names, channels[0], channels[-1])
    return conf

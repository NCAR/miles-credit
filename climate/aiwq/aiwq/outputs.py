"""Accumulate AIWQ ensemble output on the device during a rollout and turn it into an xarray Dataset.

Used as ``save_output_fn`` of ``credit.trainers.rollout_utils.run_forecast`` (members on the batch dimension):

* every step: any non-finite value raises; ``SIX_HOURLY`` 2-D fields and the lowest-level temperature
  (``T_bottom``, for MSLP in post-processing) are kept at every 6-hourly valid time;
* daily means of every 2-D model output plus pressure-level fields (Z500, U200, U850, T850; see ``pressure_level_fields``). Day ``d`` averages the four valid times
  ``init + d days + 6, 12, 18, 24 h`` (an accumulation window of 00-24 UTC for 00Z inits).
"""

from functools import partial

import numpy as np
import pandas as pd
import torch
import xarray as xr

from credit.physics_constants import GRAVITY
from credit.postblock.pressure_interp import interp_column_to_pressure_levels

RD = 287.06
LAPSE_RATE = 0.0065

SIX_HOURLY = ("TREFHT", "PRECT", "PS")
#: output name -> (field, pressure level in hPa); Z is geopotential (m2 s-2)
PRESSURE_FIELDS = {"Z500": ("Z", 500.0), "U200": ("U", 200.0), "U850": ("U", 850.0), "T850": ("T", 850.0)}


def interface_geopotential(T, Q, PS, PHIS, a_half, b_half):
    """Geopotential on layer interfaces by hypsometric integration from the surface.

    Args:
        T, Q: (L, B, H, W) temperature and specific humidity, top to bottom. PS: (B, H, W). PHIS: (B, H, W).
        a_half, b_half: (L + 1,) interface coefficients (a in Pa).

    Returns:
        (phi_half, p_half), both (L + 1, B, H, W); phi_half[L] = PHIS.
    """
    p_half = a_half.view(-1, 1, 1, 1) + b_half.view(-1, 1, 1, 1) * PS
    dphi = RD * T * (1.0 + 0.608 * Q) * torch.log(p_half[1:] / p_half[:-1])  # layer thickness (L, ...)
    above = torch.flip(torch.cumsum(torch.flip(dphi, (0,)), 0), (0,))  # sum of layers k..L-1
    phi_half = torch.cat([PHIS + above, PHIS.unsqueeze(0)], dim=0)
    return phi_half, p_half


def geopotential_at_pressure(phi_half, p_half, T_bottom, PS, PHIS, p_target):
    """Geopotential at pressure ``p_target`` (Pa), linear in ln p between interfaces (exact for isothermal layers).

    Below the surface (``p_target > PS``) it follows Trenberth et al. (1993) Eq. 15 with the lowest-level
    temperature and a standard lapse rate.
    """
    log_half = torch.log(p_half)
    log_t = torch.log(torch.as_tensor(p_target, dtype=p_half.dtype, device=p_half.device))
    k = (p_half < p_target).sum(0)  # index of the first interface at or below p_target
    above_ground = k <= p_half.shape[0] - 1
    k_hi = k.clamp(1, p_half.shape[0] - 1).unsqueeze(0)
    k_lo = k_hi - 1
    lp_lo, lp_hi = log_half.gather(0, k_lo)[0], log_half.gather(0, k_hi)[0]
    z_lo, z_hi = phi_half.gather(0, k_lo)[0], phi_half.gather(0, k_hi)[0]
    inside = z_lo + (log_t - lp_lo) / (lp_hi - lp_lo) * (z_hi - z_lo)
    ln_p_ps = log_t - torch.log(PS)
    a = LAPSE_RATE * RD / GRAVITY * ln_p_ps
    below = PHIS - RD * T_bottom * ln_p_ps * (1.0 + 0.5 * a + a**2 / 6.0)
    return torch.where(above_ground, inside, below)


def pressure_level_fields(T, Q, U, PS, PHIS, a_half, b_half, levels_hpa, chunk_size=None):
    """U, T and geopotential Z on pressure levels.

    Z comes from interface geopotential interpolated in ln p (``geopotential_at_pressure``): on 2010 CESM
    samples it matches CESM's Z500 to -2.3 m mean / 3 m RMS, where the stock gen2 ``geopotential`` (level centres)
    is 33 m too high. U and T use the stock column interpolation (constant / Trenberth extrapolation below
    ground), fed with mid-layer geopotential from the same interfaces.

    Args:
        T, Q, U: (B, L, H, W) on hybrid levels ordered top to bottom.
        PS: (B, H, W) surface pressure (Pa). PHIS: (H, W) surface geopotential (m2 s-2).
        a_half, b_half: (L + 1,) interface coefficients (a in Pa).
        levels_hpa: target pressure levels.

    Returns:
        dict ``{"U", "T", "Z"}`` of (B, n_levels, H, W).
    """
    B, L, H, W = T.shape
    phis = PHIS.expand(B, H, W)
    phi_half, p_half = interface_geopotential(T.permute(1, 0, 2, 3), Q.permute(1, 0, 2, 3), PS, phis, a_half, b_half)
    z_mid = 0.5 * (phi_half[:-1] + phi_half[1:])  # (L, B, H, W)
    a_mid, b_mid = 0.5 * (a_half[:-1] + a_half[1:]), 0.5 * (b_half[:-1] + b_half[1:])
    cols = lambda x: x.permute(0, 2, 3, 1).reshape(B * H * W, L)  # noqa: E731
    vinterp = torch.vmap(
        partial(interp_column_to_pressure_levels, temp_height=150.0),
        in_dims=(0, 0, 0, 0, 0, None, None, None),
        chunk_size=chunk_size,
    )
    plev = torch.tensor(levels_hpa, dtype=T.dtype, device=T.device) * 100.0
    out = vinterp(
        cols(U).unsqueeze(1),
        cols(T),
        cols(z_mid.permute(1, 0, 2, 3)),
        PS.reshape(-1),
        phis.reshape(-1),
        a_mid,
        b_mid,
        plev,
    )
    out = out.reshape(B, H, W, 3, len(levels_hpa)).permute(0, 3, 4, 1, 2)  # (B, 3, n_lev, H, W)
    z = torch.stack([geopotential_at_pressure(phi_half, p_half, T[:, -1], PS, phis, p) for p in plev], dim=1)
    return {"U": out[:, 0], "T": out[:, 1], "Z": z}


class EnsembleAccumulator:
    """``save_output_fn`` for ``run_forecast``: keeps 6-hourly and daily-mean fields of one member batch."""

    def __init__(
        self,
        n_steps,
        phis,
        a_half,
        b_half,
        source="CESM",
        six_hourly=SIX_HOURLY,
        pressure_fields=PRESSURE_FIELDS,
        steps_per_day=4,
        chunk_size=None,
    ):
        if n_steps % steps_per_day:
            raise ValueError(f"n_steps={n_steps} is not a whole number of days")
        self.n_steps, self.steps_per_day, self.n_days = n_steps, steps_per_day, n_steps // steps_per_day
        self.phis, self.a_half, self.b_half = phis, a_half, b_half
        self.source, self.six_hourly, self.pressure_fields, self.chunk_size = (
            source,
            tuple(six_hourly),
            pressure_fields,
            chunk_size,
        )
        self.six, self.daily, self._sum = {}, {}, {}
        self.valid_times, self.init_time, self.steps_seen = [], None, 0

    def _key(self, kind, dim, name):
        return f"{self.source}/{kind}/{dim}/{name}"

    def __call__(self, y_processed, init_time, step, fhr_per_step, save_dir=None, pool=None):
        src = y_processed[self.source]
        bad = [k for k, t in src.items() if not torch.isfinite(t).all()]
        if bad:
            raise FloatingPointError(f"non-finite values at step {step}: {bad}")
        fields = {k.split("/")[-1]: t[:, 0, 0] for k, t in src.items() if k.split("/")[2] == "2d"}
        T = src[self._key("prognostic", "3d", "T")][:, :, 0]
        fields["T_bottom"] = T[:, -1]
        if self.pressure_fields:
            levels = sorted({lev for _, lev in self.pressure_fields.values()})
            plev = pressure_level_fields(
                T,
                src[self._key("prognostic", "3d", "Qtot")][:, :, 0],
                src[self._key("prognostic", "3d", "U")][:, :, 0],
                src[self._key("prognostic", "2d", "PS")][:, 0, 0],
                self.phis.to(T.device, T.dtype),
                self.a_half.to(T.device, T.dtype),
                self.b_half.to(T.device, T.dtype),
                levels,
                self.chunk_size,
            )
            for name, (var, lev) in self.pressure_fields.items():
                fields[name] = plev[var][:, levels.index(lev)]
        if self.init_time is None:
            self.init_time = pd.Timestamp(init_time)
        for name in (*self.six_hourly, "T_bottom"):
            if name not in self.six:
                self.six[name] = np.empty((fields[name].shape[0], self.n_steps, *fields[name].shape[1:]), np.float32)
            self.six[name][:, step - 1] = fields[name].float().cpu().numpy()
        for name, value in fields.items():
            self._sum[name] = self._sum[name] + value if name in self._sum else value.clone()
        if step % self.steps_per_day == 0:
            day = step // self.steps_per_day - 1
            for name, total in self._sum.items():
                if name not in self.daily:
                    self.daily[name] = np.empty((total.shape[0], self.n_days, *total.shape[1:]), np.float32)
                self.daily[name][:, day] = (total / self.steps_per_day).float().cpu().numpy()
            self._sum = {}
        self.valid_times.append(self.init_time + pd.Timedelta(hours=fhr_per_step * step))
        self.steps_seen += 1

    def to_dataset(self, members, latitude, longitude, member_info=None, attrs=None):
        """Dataset with ``(member, time | day, latitude, longitude)`` fields; checks every step arrived."""
        if self.steps_seen != self.n_steps:
            raise RuntimeError(f"expected {self.n_steps} steps, got {self.steps_seen}")
        coords = {
            "member": np.asarray(members),
            "time": pd.DatetimeIndex(self.valid_times),
            "day": self.init_time.normalize() + pd.to_timedelta(np.arange(self.n_days), unit="D"),
            "latitude": latitude,
            "longitude": longitude,
        }
        data = {name: (("member", "time", "latitude", "longitude"), a) for name, a in self.six.items()}
        data.update(
            {f"{name}_daily": (("member", "day", "latitude", "longitude"), a) for name, a in self.daily.items()}
        )
        ds = xr.Dataset(data, coords=coords)
        for name, values in (member_info or {}).items():
            ds[name] = ("member", np.asarray(values))
        ds.attrs.update(attrs or {})
        ds.attrs["daily_mean_window"] = "day d averages valid times init + d days + 6, 12, 18, 24 h"
        return ds

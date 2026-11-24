"""CESM2 random-perturbation (RP) ensemble around each GEFS member, as in the live AIWQ pipeline.

Each GEFS member (c00, p01..p30) gets 11 copies: copy 1 is unperturbed; copies 2..11 add +/-0.15 times one of five
RP difference files (CESM2 CAM initial-condition differences from the S2S random-perturbation set, chosen per
GEFS member from the initialization month's folder). Even copies add +0.15 x file[(copy - 2) / 2], odd copies
-0.15 x file[(copy - 3) / 2]; so copies 2/3, 4/5, ... are +/- pairs. Ensemble member numbers are
``gefs_index * 11 + copy`` (1..341), the live pipeline's numbering.

Differences from the live ``make_ensemble_aiwq.py``:

* RP file numbers are drawn from a generator seeded by (init date, GEFS member) and recorded with the output
  (the live script used an unseeded ``random`` and logged the numbers to text files).
* US/VS are moved from the staggered FV grid to cell centres by averaging the two neighbouring edges
  (longitude wraps; the poles take the nearest edge) instead of xESMF bilinear regridding.
* Perturbed Qtot is clipped to [0, training max] per level, like the ICs (the live members could go negative).
* Only Q is perturbed in Qtot (as live); RAINQM/SNOWQM differences are not added.
"""

from functools import lru_cache
from os.path import join

import numpy as np
import pandas as pd
import xarray as xr

GEFS_MEMBERS = ["c00"] + [f"p{m:02d}" for m in range(1, 31)]
COPIES = 11
WEIGHT = 0.15
N_FILES = (COPIES - 1) // 2
RP_ROOT = "/glade/campaign/cesm/development/cross-wg/S2S/CESM2/CAMI/RP"
#: RP variable -> CAMulator prognostic variable
RP_VARIABLES = {"US": "U", "VS": "V", "T": "T", "Q": "Qtot", "PS": "PS"}


def rp_numbers(init, gefs_member, n_files=N_FILES, low=1, high=999):
    """Distinct RP file numbers for one GEFS member, reproducible from (init date, member)."""
    seed = int(pd.Timestamp(init).strftime("%Y%m%d")) * 100 + GEFS_MEMBERS.index(gefs_member)
    return np.random.default_rng(seed).choice(np.arange(low, high + 1), size=n_files, replace=False)


def member_table(init, gefs_members=GEFS_MEMBERS, copies=COPIES, weight=WEIGHT):
    """One row per ensemble member: GEFS parent, copy, RP file number (0 = none) and signed weight."""
    rows = []
    for g, gefs in enumerate(gefs_members):
        numbers = rp_numbers(init, gefs)
        for copy in range(1, copies + 1):
            if copy == 1:
                number, w = 0, 0.0
            elif copy % 2 == 0:
                number, w = numbers[(copy - 2) // 2], weight
            else:
                number, w = numbers[(copy - 3) // 2], -weight
            rows.append(
                {
                    "member": GEFS_MEMBERS.index(gefs) * copies + copy,
                    "gefs": gefs,
                    "copy": copy,
                    "rp_file": int(number),
                    "weight": w,
                }
            )
    return pd.DataFrame(rows).set_index("member")


def rp_path(init, number, root=RP_ROOT):
    month = pd.Timestamp(init).month
    return join(root, f"{month:02d}", f"CESM2.cam.i.M{month:02d}.diff.{number}.nc")


def unstagger(us, vs):
    """Move FV-staggered winds to cell centres.

    Args:
        us: (lev, slat, lon) zonal wind on the n_lat-1 latitude edges.
        vs: (lev, lat, slon) meridional wind on longitude edges, slon[i] = lon[i] - dlon/2.

    Returns:
        (u, v) on (lev, lat, lon).
    """
    u = np.empty((us.shape[0], us.shape[1] + 1, us.shape[2]), dtype=us.dtype)
    u[:, 1:-1] = 0.5 * (us[:, :-1] + us[:, 1:])
    u[:, 0], u[:, -1] = us[:, 0], us[:, -1]
    v = 0.5 * (vs + np.roll(vs, -1, axis=-1))
    return u, v


@lru_cache(maxsize=64)
def load_rp(path):
    """RP differences on the CAMulator grid as float32 arrays keyed by CAMulator variable names."""
    with xr.open_dataset(path) as ds:
        ds = ds[list(RP_VARIABLES)].isel(time=0).load()
        if ds["lat"].values[0] > ds["lat"].values[-1]:
            raise ValueError(f"{path}: expected latitude south to north")
        u, v = unstagger(ds["US"].values, ds["VS"].values)
        out = {"U": u, "V": v, "T": ds["T"].values, "Qtot": ds["Q"].values, "PS": ds["PS"].values}
    return {k: np.ascontiguousarray(a, dtype=np.float32) for k, a in out.items()}


def perturb_state(state, rp, weight, qtot_max):
    """Return ``state`` + ``weight`` x ``rp`` with Qtot clipped to [0, qtot_max[level]].

    Args:
        state: dict of CAMulator variable -> array/tensor, 3-D variables (lev, lat, lon), PS (lat, lon).
        rp: output of ``load_rp``.
        weight: signed perturbation weight (0 returns the state unchanged).
        qtot_max: per-level upper bound for Qtot.
    """
    if weight == 0:
        return dict(state)
    out = {}
    for name, value in state.items():
        out[name] = value + weight * rp[name] if name in rp else value
    upper = np.asarray(qtot_max, dtype=np.float32)[:, None, None]
    out["Qtot"] = np.clip(out["Qtot"], 0.0, upper)
    return out

"""Derived fields and display-unit conversion for the viewer.

Only things computable from the raw output with a one-liner live here. Pressure-level interpolation and MSLP
(``credit.interp``) need static fields and are intentionally not done on the fly.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from .reader import Field, ForecastStore, UnknownVariableError

G = 9.80665  # m s-2, standard gravity

# derived name -> (long_name, candidate (u, v) component pairs). Output variable names depend on the config
# (short names like U/V, or the long ERA5 names), so the pairs are tried in order and the first one present wins.
DERIVED = {
    "wind_speed": ("Wind speed", (("U", "V"), ("u_component_of_wind", "v_component_of_wind"))),
    "wind_speed_10m": ("10 m wind speed", (("VAR_10U", "VAR_10V"),)),
}


def derived_variables(base: list[dict]) -> list[dict]:
    """Variable entries for derived fields whose inputs all exist with identical levels."""
    by_name = {v["name"]: v for v in base}
    out = []
    for name, (long_name, pairs) in DERIVED.items():
        for parts in pairs:
            if all(p in by_name for p in parts) and len({repr(by_name[p]["levels"]) for p in parts}) == 1:
                first = by_name[parts[0]]
                out.append({"name": name, "units": first["units"], "long_name": long_name, "levels": first["levels"]})
                break  # first matching pair wins
    return out


def get_field(store: ForecastStore, run: str, fhr: int, var: str, level=None) -> Field:
    """Like ``ForecastStore.get_field`` but also resolves derived names."""
    if var not in DERIVED:
        return store.get_field(run, fhr, var, level)
    long_name, pairs = DERIVED[var]
    for u_name, v_name in pairs:
        try:
            u = store.get_field(run, fhr, u_name, level)
        except UnknownVariableError:
            continue  # this naming scheme is not in the data; try the next
        v = store.get_field(run, fhr, v_name, level)
        return Field(np.hypot(u.data, v.data), u.lat, u.lon, u.units, long_name)
    wanted = " or ".join(f"{u}/{v}" for u, v in pairs)
    raise UnknownVariableError(f"derived variable {var!r} needs {wanted} in the data")


def convert_units(field: Field, var: str) -> Field:
    """Convert to common display units: K->degC, Pa->hPa, geopotential (m2 s-2)->dam. Others unchanged."""
    units: Optional[str] = (field.units or "").strip()
    data, new_units = field.data, field.units
    if units == "K":
        data, new_units = data - np.float32(273.15), "degC"
    elif units == "Pa":
        data, new_units = data / np.float32(100.0), "hPa"
    elif units in ("m**2 s**-2", "m2 s-2", "m^2/s^2") and var.upper().startswith("Z"):
        data, new_units = data / np.float32(G * 10.0), "dam"
    return Field(data.astype(np.float32, copy=False), field.lat, field.lon, new_units, field.long_name)

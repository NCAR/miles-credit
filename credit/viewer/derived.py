"""Derived fields and display-unit conversion for the viewer.

Only things computable from the raw output with a one-liner live here. Pressure-level interpolation and MSLP
(``credit.interp``) need static fields and are intentionally not done on the fly.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

import numpy as np

from .reader import Field, ForecastStore, UnknownVariableError

G = 9.80665  # m s-2, standard gravity

# Fallback units for files that carry no `units` attribute (for example `output.metadata: null`). CREDIT writes
# physical units, so these are what the values are in. Only variables whose units are unambiguous are listed:
# accumulated fields (precipitation, fluxes) are left out on purpose, so they stay unlabeled rather than wrong.
DEFAULT_UNITS = {
    # short names, as in credit/metadata/era5.yaml
    "T": "K",
    "t2m": "K",
    "T500": "K",
    "Q": "kg kg**-1",
    "Q500": "kg kg**-1",
    "U": "m s**-1",
    "V": "m s**-1",
    "U500": "m s**-1",
    "V500": "m s**-1",
    "SP": "Pa",
    "mean_sea_level_pressure": "Pa",
    "Z": "m**2 s**-2",
    "Z500": "m**2 s**-2",
    # long ERA5 / WeatherBench2 names
    "temperature": "K",
    "2m_temperature": "K",
    "VAR_2T": "K",
    "specific_humidity": "kg kg**-1",
    "specific_total_water": "kg kg**-1",
    "u_component_of_wind": "m s**-1",
    "v_component_of_wind": "m s**-1",
    "VAR_10U": "m s**-1",
    "VAR_10V": "m s**-1",
    "surface_pressure": "Pa",
    "geopotential": "m**2 s**-2",
}


def default_units(name: str) -> Optional[str]:
    """Fallback units for a variable name.

    Args:
        name: Variable name as it appears in the data.

    Returns:
        The units string from :data:`DEFAULT_UNITS`, or ``None`` if the name is not in the table.
    """
    return DEFAULT_UNITS.get(name)


def fill_default_units(variables: list[dict]) -> list[dict]:
    """Fill missing units from the fallback table.

    Args:
        variables: Entries as returned by ``ForecastStore.variables``.

    Returns:
        Copies of the entries with a ``units_inferred`` flag. ``units`` is filled from :data:`DEFAULT_UNITS` only when
        the file has no ``units`` attribute (``None``); explicit units, even an empty string, are kept.
    """
    out = []
    for v in variables:
        v = dict(v)
        v["units_inferred"] = False
        if v.get("units") is None and default_units(v["name"]):  # only a *missing* attribute; "" is explicit
            v["units"], v["units_inferred"] = default_units(v["name"]), True
        out.append(v)
    return out


# derived name -> (long_name, candidate (u, v) component pairs). Output variable names depend on the config
# (short names like U/V, or the long ERA5 names), so the pairs are tried in order and the first one present wins.
DERIVED = {
    "wind_speed": ("Wind speed", (("U", "V"), ("u_component_of_wind", "v_component_of_wind"))),
    "wind_speed_10m": ("10 m wind speed", (("VAR_10U", "VAR_10V"),)),
}


def derived_variables(base: list[dict]) -> list[dict]:
    """Variable entries for derived fields whose inputs all exist.

    Args:
        base: Entries as returned by :func:`fill_default_units`.

    Returns:
        One entry per derived name in :data:`DERIVED` whose component variables are present with identical levels
        (the first matching naming pair wins).
    """
    by_name = {v["name"]: v for v in base}
    out = []
    for name, (long_name, pairs) in DERIVED.items():
        for parts in pairs:
            if all(p in by_name for p in parts) and len({repr(by_name[p]["levels"]) for p in parts}) == 1:
                first = by_name[parts[0]]
                out.append(
                    {
                        "name": name,
                        "units": first["units"],
                        "units_inferred": first.get("units_inferred", False),
                        "long_name": long_name,
                        "levels": first["levels"],
                    }
                )
                break  # first matching pair wins
    return out


def _with_default_units(f: Field, name: str) -> Field:
    """``f`` with fallback units filled in when the file has no ``units`` attribute and the name is known.

    Units the file states, even an empty string, are never replaced.
    """
    if f.units is not None or not default_units(name):
        return f
    return replace(f, units=default_units(name), units_inferred=True)


def get_field(store: ForecastStore, run: str, fhr: int, var: str, level=None) -> Field:
    """Read a field, resolving derived names and filling in fallback units.

    Args:
        store: The forecast store to read from.
        run: Run name.
        fhr: Forecast hour.
        var: A variable name or a key of :data:`DERIVED` (for example ``wind_speed``).
        level: Level value for 3-D variables.

    Returns:
        The field, with units filled from the fallback table if the file has none.

    Raises:
        KeyError: If the variable (or a complete component pair for a derived one) is not in the data, or the run,
            hour or level is unknown.
        ValueError: If the grid is not a regular latitude/longitude grid.
    """
    if var not in DERIVED:
        return _with_default_units(store.get_field(run, fhr, var, level), var)
    long_name, pairs = DERIVED[var]
    for u_name, v_name in pairs:
        try:
            u = _with_default_units(store.get_field(run, fhr, u_name, level), u_name)
            v = store.get_field(run, fhr, v_name, level)
        except UnknownVariableError:
            continue  # this naming scheme is incomplete or absent in the data; try the next
        return Field(np.hypot(u.data, v.data), u.lat, u.lon, u.units, long_name, u.units_inferred)
    wanted = " or ".join(f"{u}/{v}" for u, v in pairs)
    raise UnknownVariableError(f"derived variable {var!r} needs {wanted} in the data")


_SPEED_UNITS = ("m s**-1", "m s-1", "m/s", "m s^-1")
_GEOPOTENTIAL_UNITS = ("m**2 s**-2", "m2 s-2", "m^2/s^2")
_F32 = np.float32

# unit class -> (default display units or None, {target units: converter or None for "no change"}). The first
# target of each class is the native unit. Targets are API names; the page prettifies them.
_CLASSES = {
    "K": (
        "degC",
        {
            "K": None,
            "degC": lambda d: d - _F32(273.15),
            "degF": lambda d: (d - _F32(273.15)) * _F32(1.8) + _F32(32.0),
        },
    ),
    "Pa": ("hPa", {"Pa": None, "hPa": lambda d: d / _F32(100.0)}),
    "geopotential": (
        "dam",
        {"m**2 s**-2": None, "dam": lambda d: d / _F32(G * 10.0), "m": lambda d: d / _F32(G)},
    ),
    "speed": (
        None,
        {
            "m s**-1": None,
            "kt": lambda d: d * _F32(1.943844),
            "mph": lambda d: d * _F32(2.236936),
            "km/h": lambda d: d * _F32(3.6),
        },
    ),
}


def _unit_class(units: Optional[str], var: str) -> Optional[str]:
    """The conversion class of a field, from its units (and, for geopotential, its name).

    Args:
        units: Units string from the file (may be ``None``).
        var: Variable name.

    Returns:
        ``"K"``, ``"Pa"``, ``"geopotential"`` or ``"speed"``, or ``None`` if no display conversion exists.
    """
    u = (units or "").strip()
    if u == "K":
        return "K"
    if u == "Pa":
        return "Pa"
    if u in _GEOPOTENTIAL_UNITS and (var.upper().startswith("Z") or var.lower() == "geopotential"):
        return "geopotential"
    if u in _SPEED_UNITS:
        return "speed"
    return None


def unit_options(units: Optional[str], var: str) -> list[str]:
    """Display units a field can be shown in.

    Args:
        units: The field's units string (may be ``None``).
        var: Variable name.

    Returns:
        The native units first, then the alternatives (for example ``["K", "degC", "degF"]``); an empty list if the
        field has no display conversions.
    """
    cls = _unit_class(units, var)
    return list(_CLASSES[cls][1]) if cls else []


def is_convertible(units: Optional[str], var: str) -> bool:
    """Whether :func:`convert_units` would change a field with these units.

    Args:
        units: The field's units string (may be ``None``).
        var: Variable name (geopotential is recognized by name).

    Returns:
        ``False`` for no units, or units such as m s-1 that have no *default* display conversion.
    """
    cls = _unit_class(units, var)
    return cls is not None and _CLASSES[cls][0] is not None


def convert_to(field: Field, var: str, target: str) -> Field:
    """Convert a field to specific display units.

    Args:
        field: The field to convert.
        var: Variable name, used to recognize geopotential.
        target: One of :func:`unit_options` for this field (the native units return the field unchanged).

    Returns:
        A new field with converted data and ``units == target``, or ``field`` itself for the native units.

    Raises:
        ValueError: If ``target`` is not available for this field.
    """
    cls = _unit_class(field.units, var)
    if cls is None:
        if target == field.units:
            return field
        raise ValueError(f"{var!r} has units {field.units!r}, which cannot be converted to {target!r}")
    table = _CLASSES[cls][1]
    if target not in table:
        raise ValueError(f"cannot show {var!r} in {target!r}; available: {list(table)}")
    func = table[target]
    if func is None:
        return field
    return replace(field, data=func(field.data).astype(np.float32, copy=False), units=target)


def convert_units(field: Field, var: str) -> Field:
    """Convert to the default display units: K to degC, Pa to hPa, geopotential (m2 s-2) to dam.

    Args:
        field: The field to convert.
        var: The variable name, used to recognize geopotential.

    Returns:
        A new field with converted data and units, or ``field`` itself if there is no default conversion.
    """
    cls = _unit_class(field.units, var)
    default = _CLASSES[cls][0] if cls else None
    return convert_to(field, var, default) if default else field

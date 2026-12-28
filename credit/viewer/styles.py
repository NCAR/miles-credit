"""Display defaults for the viewer: colormaps, contour spacing, value ranges and basemaps.

The defaults live in ``credit/metadata/viewer_defaults.yaml``; a user file passed as ``--styles`` is merged into
them key by key. Everything is validated up front so a typo fails at startup with a clear message rather than
as a blank map in the browser.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Optional

import yaml

DEFAULTS_PATH = Path(__file__).resolve().parents[1] / "metadata" / "viewer_defaults.yaml"
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
_TYPE_KEYS = {"label", "names", "match_units", "colormap", "units", "range", "contour_interval"}
_STYLE_KEYS = {"colormap", "units", "range", "contour_interval"}


def _read(path: Path) -> dict:
    """Parse a styles YAML file.

    Args:
        path: File to read.

    Returns:
        The top-level mapping.

    Raises:
        ValueError: If the file is not valid YAML or its top level is not a mapping.
    """
    try:
        data = yaml.safe_load(path.read_text())
    except yaml.YAMLError as e:
        raise ValueError(f"{path}: invalid YAML: {e}") from e
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    return data


def _merge(base: dict, extra: dict) -> dict:
    """Merge a user styles mapping into the defaults, key by key.

    ``colormaps``, ``variable_types`` and ``basemaps`` are merged per entry (a variable type given in both has its
    keys combined); ``default_style`` is merged per key; ``default_basemap`` is replaced.

    Args:
        base: The defaults (not modified).
        extra: The user's mapping.

    Returns:
        A new merged mapping.
    """
    out = copy.deepcopy(base)
    for section in ("colormaps", "basemaps"):
        out.setdefault(section, {}).update(extra.get(section) or {})
    for name, entry in (extra.get("variable_types") or {}).items():
        out.setdefault("variable_types", {}).setdefault(name, {}).update(entry or {})
    out.setdefault("default_style", {}).update(extra.get("default_style") or {})
    if "default_basemap" in extra:
        out["default_basemap"] = extra["default_basemap"]
    unknown = set(extra) - {"colormaps", "basemaps", "variable_types", "default_style", "default_basemap"}
    if unknown:
        raise ValueError(f"unknown top-level key(s) in styles file: {sorted(unknown)}")
    return out


def _check_style(where: str, entry: dict, colormaps: dict, allowed: set) -> None:
    """Validate the display keys shared by ``default_style`` and each variable type.

    Args:
        where: Name used in error messages.
        entry: The mapping to check.
        colormaps: Known colormap names.
        allowed: Keys that may appear.

    Raises:
        ValueError: On an unknown key, unknown colormap, or a malformed ``range`` / ``contour_interval``.
    """
    extra = set(entry) - allowed
    if extra:
        raise ValueError(f"{where}: unknown key(s) {sorted(extra)}; allowed: {sorted(allowed)}")
    if entry.get("colormap") is not None and entry["colormap"] not in colormaps:
        raise ValueError(f"{where}: unknown colormap {entry['colormap']!r}; known: {sorted(colormaps)}")
    rng = entry.get("range")
    if rng is not None and not (
        isinstance(rng, (list, tuple))
        and len(rng) == 2
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in rng)
        and rng[0] < rng[1]
    ):
        raise ValueError(f"{where}: range must be [min, max] with min < max, or null (got {rng!r})")
    ci = entry.get("contour_interval")
    if ci is not None and not (isinstance(ci, (int, float)) and not isinstance(ci, bool) and ci > 0):
        raise ValueError(f"{where}: contour_interval must be a positive number or null (got {ci!r})")
    if entry.get("units") is not None and not isinstance(entry["units"], str):
        raise ValueError(f"{where}: units must be a string or null")


def _validate(styles: dict) -> None:
    """Check a merged styles mapping.

    Args:
        styles: The merged mapping.

    Raises:
        ValueError: With a message naming the offending entry.
    """
    cmaps = styles.get("colormaps") or {}
    if not cmaps:
        raise ValueError("styles: no colormaps defined")
    for name, colors in cmaps.items():
        if not (
            isinstance(colors, list) and len(colors) >= 2 and all(isinstance(c, str) and _HEX.match(c) for c in colors)
        ):
            raise ValueError(f"colormaps.{name}: expected a list of at least 2 colors like '#0057C2'")
    default = styles.get("default_style") or {}
    _check_style("default_style", default, cmaps, _STYLE_KEYS)
    if default.get("colormap") is None:
        raise ValueError("default_style.colormap is required")
    for name, entry in (styles.get("variable_types") or {}).items():
        where = f"variable_types.{name}"
        _check_style(where, entry, cmaps, _TYPE_KEYS)
        for key in ("names", "match_units"):
            vals = entry.get(key, [])
            if not (isinstance(vals, list) and all(isinstance(v, str) for v in vals)):
                raise ValueError(f"{where}.{key}: expected a list of strings")
    bases = styles.get("basemaps") or {}
    if not bases:
        raise ValueError("styles: no basemaps defined")
    for name, entry in bases.items():
        if not (
            isinstance(entry, dict)
            and isinstance(entry.get("label"), str)
            and isinstance(entry.get("style"), (str, dict))
        ):
            raise ValueError(f"basemaps.{name}: needs a string `label` and a `style` (URL string or style mapping)")
    if styles.get("default_basemap") not in bases:
        raise ValueError(f"default_basemap {styles.get('default_basemap')!r} is not in basemaps {sorted(bases)}")


def load_styles(user_path: Optional[str] = None) -> dict:
    """Load the viewer styles: packaged defaults, optionally merged with a user file.

    Args:
        user_path: Optional YAML file whose entries override or extend the defaults.

    Returns:
        A mapping with ``colormaps``, ``default_style``, ``variable_types`` (each entry fully resolved against
        ``default_style``, with ``names`` and ``match_units`` always present), ``default_basemap`` and ``basemaps``.

    Raises:
        FileNotFoundError: If ``user_path`` does not exist.
        ValueError: If a file is not valid YAML or fails validation.
    """
    styles = _read(DEFAULTS_PATH)
    if user_path is not None:
        p = Path(user_path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"styles file not found: {p}")
        styles = _merge(styles, _read(p))
    _validate(styles)
    default = styles["default_style"]
    resolved = {}
    for name, entry in (styles.get("variable_types") or {}).items():
        full = {**default, **{k: v for k, v in entry.items() if k not in ("names", "match_units")}}
        full["label"] = entry.get("label", name)
        full["names"] = list(entry.get("names", []))
        full["match_units"] = list(entry.get("match_units", []))
        resolved[name] = full
    styles["variable_types"] = resolved
    return styles


def style_name(styles: dict, name: str, units: Optional[str]) -> str:
    """The variable type whose style applies to a variable.

    Args:
        styles: Mapping from :func:`load_styles`.
        name: Variable name as it appears in the data.
        units: The variable's units as stored in the file, or ``None``.

    Returns:
        The first variable type listing ``name``; otherwise the first whose ``match_units`` contains ``units``;
        otherwise ``"default"``.
    """
    types = styles["variable_types"]
    for tname, t in types.items():
        if name in t["names"]:
            return tname
    if units:
        for tname, t in types.items():
            if units in t["match_units"]:
                return tname
    return "default"

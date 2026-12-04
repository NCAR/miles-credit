"""Read CREDIT forecast output (gen2 ``ForecastWriter`` and realtime ``pred_*.nc``) for the web viewer.

Two on-disk layouts are understood, under a common *root* directory:

* **gen2** (``credit rollout``): ``<root>/<YYYYMMDD_HHMMZ>/<name>.nc|.zarr`` where each file holds one or more
  forecast steps with dims ``(time[, level], latitude, longitude)`` and data variables named directly
  (``T``, ``U``, ``SP`` ...). The forecast hour is ``valid_time - init`` with ``init`` parsed from the run directory name.
* **realtime** (``credit realtime``): ``<root>/<YYYY-MM-DDTHH>Z/pred_<init>Z_<FHR:03d>.nc``, one file per step with a
  single ``time`` entry and a ``forecast_hour`` variable.

``root`` may itself be a single run directory. This module has no web dependencies so it can be tested and
reused on its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr

_GEN2_RUN = re.compile(r"^\d{8}_\d{4}Z$")
_RT_RUN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}Z$")
_RT_FILE = re.compile(r"^pred_.*_(\d{3,})\.nc$")
_DATA_SUFFIXES = (".nc", ".zarr")
# Coordinate-like names that never hold a plottable field.
_NON_FIELD = {"time", "forecast_hour", "latitude", "longitude", "level", "lat", "lon"}


@dataclass
class Field:
    """One 2-D field ready to ship to the browser.

    ``data`` is float32, shaped ``(n_lat, n_lon)``, ordered **south-to-north** (row 0 is the southernmost
    latitude) with longitudes in ``[-180, 180)`` ascending.
    """

    data: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    units: Optional[str] = None
    long_name: Optional[str] = None

    @property
    def bounds(self) -> dict:
        """Cell-center extent of the grid, ``{lon_min, lon_max, lat_min, lat_max}``."""
        return {
            "lon_min": float(self.lon[0]),
            "lon_max": float(self.lon[-1]),
            "lat_min": float(self.lat[0]),
            "lat_max": float(self.lat[-1]),
        }


def parse_run_init(run: str) -> Optional[pd.Timestamp]:
    """Parse a run directory name (either layout) into its init time, or ``None``."""
    try:
        if _GEN2_RUN.match(run):
            return pd.Timestamp(run[:-1].replace("_", "T"))
        if _RT_RUN.match(run):
            return pd.Timestamp(run[:-1])
    except ValueError:
        pass
    return None


def _open(path: Path) -> xr.Dataset:
    if path.suffix == ".zarr":
        return xr.open_dataset(path, engine="zarr", chunks=None)
    return xr.open_dataset(path)


def _lat_lon_names(ds: xr.Dataset) -> tuple[str, str]:
    for lat, lon in (("latitude", "longitude"), ("lat", "lon")):
        if lat in ds.coords and lon in ds.coords:
            return lat, lon
    raise ValueError("dataset has no 1-D latitude/longitude coordinates (curvilinear grids are not supported)")


def _field_vars(ds: xr.Dataset) -> list[str]:
    """Data variables that are plottable maps (have lat/lon dims)."""
    out = []
    for name, da in ds.data_vars.items():
        if name in _NON_FIELD:
            continue
        if {"latitude", "longitude"} <= set(da.dims) or {"lat", "lon"} <= set(da.dims):
            out.append(name)
    return out


class ForecastStore:
    """Index and read forecast output under ``root``. Rescans on a miss so realtime runs can grow."""

    def __init__(self, root):
        self.root = Path(root).expanduser()
        if not self.root.is_dir():
            raise FileNotFoundError(f"forecast directory not found: {self.root}")
        # run name -> {forecast hour -> [(path, time index)]}
        self._index: dict[str, dict[int, tuple[Path, int]]] = {}
        self.refresh()

    # ------------------------------------------------------------------ indexing
    def _run_dirs(self) -> dict[str, Path]:
        """Map run name -> directory. The root itself counts as one run if it holds data files."""
        if any(self.root.glob("pred_*.nc")) or any(p.suffix in _DATA_SUFFIXES for p in self.root.iterdir()):
            return {self.root.name: self.root}
        return {d.name: d for d in sorted(self.root.iterdir()) if d.is_dir() and parse_run_init(d.name) is not None}

    def refresh(self) -> None:
        """Rebuild the file index from disk."""
        index: dict[str, dict[int, tuple[Path, int]]] = {}
        for run, d in self._run_dirs().items():
            index[run] = self._index_run(run, d)
        self._index = index

    @staticmethod
    def _index_run(run: str, d: Path) -> dict[int, tuple[Path, int]]:
        init = parse_run_init(run)
        steps: dict[int, tuple[Path, int]] = {}
        for p in sorted(d.iterdir()):
            if p.suffix not in _DATA_SUFFIXES:
                continue
            m = _RT_FILE.match(p.name)
            if m:  # realtime: forecast hour is in the file name, one step per file
                steps[int(m.group(1))] = (p, 0)
                continue
            try:
                with _open(p) as ds:
                    times = pd.to_datetime(ds["time"].values).tolist()
            except Exception:
                continue  # unreadable / partially written file: skip, rescan will retry
            base = init if init is not None else (times[0] if times else None)
            for i, t in enumerate(times):
                fhr = int(round((t - base).total_seconds() / 3600.0))
                steps[fhr] = (p, i)
        return dict(sorted(steps.items()))

    # ------------------------------------------------------------------ queries
    def runs(self) -> list[str]:
        """Run names, newest first."""
        return sorted(self._index, reverse=True)

    def forecast_hours(self, run: str) -> list[int]:
        """Forecast hours available for ``run``, ascending."""
        return list(self._steps(run))

    def _steps(self, run: str) -> dict[int, tuple[Path, int]]:
        if run not in self._index:
            self.refresh()
        if run not in self._index:
            raise KeyError(f"unknown run {run!r}")
        return self._index[run]

    def variables(self, run: str) -> list[dict]:
        """Plottable variables for ``run``: ``{name, units, long_name, levels}`` (``levels`` is ``None`` for 2-D)."""
        steps = self._steps(run)
        if not steps:
            return []
        path, _ = next(iter(steps.values()))
        out = []
        with _open(path) as ds:
            for name in _field_vars(ds):
                da = ds[name]
                levels = [_scalar(v) for v in ds["level"].values] if "level" in da.dims else None
                out.append(
                    {
                        "name": name,
                        "units": da.attrs.get("units"),
                        "long_name": da.attrs.get("long_name"),
                        "levels": levels,
                    }
                )
        return out

    def get_field(self, run: str, fhr: int, var: str, level=None) -> Field:
        """Read one 2-D field. Raises ``KeyError`` for an unknown run/hour/variable/level."""
        steps = self._steps(run)
        if fhr not in steps:
            self.refresh()
            steps = self._steps(run)
        if fhr not in steps:
            raise KeyError(f"forecast hour {fhr} not available for run {run!r}")
        path, tidx = steps[fhr]
        with _open(path) as ds:
            if var not in _field_vars(ds):
                raise KeyError(f"unknown variable {var!r}")
            lat_name, lon_name = _lat_lon_names(ds)
            da = ds[var]
            if "time" in da.dims:
                da = da.isel(time=tidx)
            if "level" in da.dims:
                if level is None:
                    raise KeyError(f"variable {var!r} is 3-D; a level is required")
                avail = np.asarray(ds["level"].values)
                hit = np.flatnonzero(np.isclose(avail.astype(float), float(level)))
                if hit.size == 0:
                    raise KeyError(f"level {level!r} not available for {var!r}")
                da = da.isel(level=int(hit[0]))
            # any leftover size-1 dims (e.g. ensemble) are squeezed; anything bigger is unsupported
            da = da.squeeze(drop=True)
            if da.ndim != 2:
                raise KeyError(f"variable {var!r} has unsupported dims {da.dims}")
            da = da.transpose(lat_name, lon_name)
            data = np.asarray(da.values, dtype=np.float32)
            lat = np.asarray(ds[lat_name].values, dtype=np.float64)
            lon = np.asarray(ds[lon_name].values, dtype=np.float64)
            return _normalize(data, lat, lon, da.attrs.get("units"), da.attrs.get("long_name"))


def _scalar(v):
    v = v.item() if hasattr(v, "item") else v
    return int(v) if isinstance(v, (int, np.integer)) or float(v).is_integer() else float(v)


def _normalize(data, lat, lon, units, long_name) -> Field:
    """Orient to south-to-north rows and wrap longitudes to ``[-180, 180)`` ascending."""
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        data = data[::-1]
    lon = ((lon + 180.0) % 360.0) - 180.0
    order = np.argsort(lon, kind="stable")
    if not np.array_equal(order, np.arange(lon.size)):
        lon = lon[order]
        data = data[:, order]
    return Field(np.ascontiguousarray(data), lat, lon, units, long_name)

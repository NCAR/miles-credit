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

import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger(__name__)

_GEN2_RUN = re.compile(r"^\d{8}_\d{4}Z$")
_RT_RUN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}Z$")
_RT_FILE = re.compile(r"^pred_.*_(\d{3,})\.nc$")
_DATA_SUFFIXES = (".nc", ".zarr")
# Coordinate-like names that never hold a plottable field.
_PLAIN_DIMS = {"time", "level", "latitude", "longitude", "lat", "lon"}
_NON_FIELD = {"time", "forecast_hour", "latitude", "longitude", "level", "lat", "lon"}


class UnknownVariableError(KeyError):
    """The requested variable is not in the data.

    A ``KeyError`` subclass, so callers may catch either.
    """


class UnreadableFileError(KeyError):
    """A data file exists but cannot be read (corrupt, or still being written).

    A ``KeyError`` subclass so the HTTP layer reports it as a 404 for that hour.
    """


@dataclass
class Field:
    """One 2-D field ready to ship to the browser.

    ``data`` is float32, shaped ``(n_lat, n_lon)``, ordered **south-to-north** (row 0 is the southernmost
    latitude) with longitudes ascending from ``-180``. A global grid gets one extra wrapped column (a copy of the
    first, at ``+180``) so the field closes at the dateline with no gap; regional grids are left as they are.
    """

    data: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    units: Optional[str] = None
    long_name: Optional[str] = None
    units_inferred: bool = False  # True when ``units`` came from a fallback table, not from the file

    @property
    def bounds(self) -> dict:
        """Cell-center extent of the grid.

        Returns:
            ``{lon_min, lon_max, lat_min, lat_max}`` in degrees.
        """
        return {
            "lon_min": float(self.lon[0]),
            "lon_max": float(self.lon[-1]),
            "lat_min": float(self.lat[0]),
            "lat_max": float(self.lat[-1]),
        }


def parse_run_init(run: str) -> Optional[pd.Timestamp]:
    """Parse a run directory name (either layout) into its init time.

    Args:
        run: Directory name, ``YYYYMMDD_HHMMZ`` (gen2 ``credit rollout``) or ``YYYY-MM-DDTHHZ`` (``credit realtime``).

    Returns:
        The init time, or ``None`` if the name matches neither layout.
    """
    try:
        if _GEN2_RUN.match(run):
            return pd.Timestamp(run[:-1].replace("_", "T"))
        if _RT_RUN.match(run):
            return pd.Timestamp(run[:-1])
    except ValueError:
        pass
    return None


def _open(path: Path) -> xr.Dataset:
    """Open a NetCDF or zarr file lazily as an xarray dataset.

    Args:
        path: A ``.nc`` file or ``.zarr`` directory.
    """
    if path.suffix == ".zarr":
        return xr.open_dataset(path, engine="zarr", chunks=None)
    return xr.open_dataset(path)


def _lat_lon_names(ds: xr.Dataset) -> tuple[str, str]:
    """Names of the 1-D lat/lon coordinates. Raises ``ValueError`` for grids the viewer cannot draw."""
    for lat, lon in (("latitude", "longitude"), ("lat", "lon")):
        if lat in ds.coords and lon in ds.coords:
            if ds[lat].ndim != 1 or ds[lon].ndim != 1:
                raise ValueError(
                    "curvilinear grids (2-D latitude/longitude) are not supported; the viewer needs a regular "
                    "latitude/longitude grid"
                )
            return lat, lon
    raise ValueError(
        "dataset has no latitude/longitude coordinates; the viewer needs a regular latitude/longitude grid"
    )


# A coordinate may deviate from perfectly even spacing by this fraction of a grid cell before we refuse to
# draw it: autumnplot-gl places points assuming uniform spacing, so a bigger deviation would shift data on the map.
_UNIFORM_TOL_CELLS = 0.1


def _require_uniform(x: np.ndarray, name: str) -> None:
    """Raise ``ValueError`` unless ``x`` is evenly spaced (e.g. rejects Gaussian latitudes)."""
    if x.size < 3:
        return
    step = (x[-1] - x[0]) / (x.size - 1)
    if step == 0 or np.max(np.abs(x - (x[0] + step * np.arange(x.size)))) > _UNIFORM_TOL_CELLS * abs(step):
        raise ValueError(
            f"{name} is not evenly spaced (for example a Gaussian grid), which the viewer cannot draw without "
            "distortion; regrid the output to a regular latitude/longitude grid first"
        )


def _read_times(ds: xr.Dataset) -> list:
    """The ``time`` values as a list: ``pd.Timestamp`` for standard calendars, ``cftime`` objects otherwise."""
    vals = np.atleast_1d(ds["time"].values)
    if np.issubdtype(vals.dtype, np.datetime64):
        return list(pd.to_datetime(vals))
    return list(vals)


def _hours_since(times: list, init: Optional[pd.Timestamp]) -> list[int]:
    """Whole forecast hours of each time relative to ``init`` (or to the first time when ``init`` is unknown)."""
    if not times:
        return []
    t0 = times[0]
    if isinstance(t0, pd.Timestamp):
        base = init if init is not None else t0
    else:  # cftime object from a non-standard calendar (noleap, 360_day, ...): build init in the same calendar
        base = t0
        if init is not None:
            try:
                base = t0.replace(
                    year=init.year, month=init.month, day=init.day, hour=init.hour, minute=init.minute, second=0,
                    microsecond=0,
                )  # fmt: skip
            except ValueError:  # init date does not exist in that calendar (e.g. Feb 29 in noleap)
                pass
    return [int(round((t - base).total_seconds() / 3600.0)) for t in times]


def _field_vars(ds: xr.Dataset) -> list[str]:
    """Data variables that are plottable maps: lat/lon dims, plus only ``time``, ``level`` or size-1 extras.

    Variables with other non-trivial dimensions (a pressure axis, ensemble members) cannot be drawn as one map
    yet, so they are not offered rather than listed and then failing.
    """
    out = []
    for name, da in ds.data_vars.items():
        if name in _NON_FIELD:
            continue
        if not ({"latitude", "longitude"} <= set(da.dims) or {"lat", "lon"} <= set(da.dims)):
            continue
        if any(d not in _PLAIN_DIMS and da.sizes[d] != 1 for d in da.dims):
            continue
        out.append(name)
    return out


class ForecastStore:
    """Index and read forecast output under a root directory.

    The root holds either run directories (``YYYYMMDD_HHMMZ`` or ``YYYY-MM-DDTHHZ``) or, if it has none, data files
    that count as a single run. The index is rebuilt by :meth:`refresh`; only new or changed files are opened. All
    index updates and file reads are serialized by an internal lock because the netCDF/HDF5 libraries are not
    thread-safe, so one store can be shared by the server's worker threads.

    Args:
        root: Directory to serve. ``~`` is expanded.

    Raises:
        FileNotFoundError: If ``root`` is not a directory.
    """

    def __init__(self, root):
        self.root = Path(root).expanduser()
        if not self.root.is_dir():
            raise FileNotFoundError(f"forecast directory not found: {self.root}")
        # run name -> {forecast hour -> (path, time index)}
        self._index: dict[str, dict[int, tuple[Path, int]]] = {}
        # file -> (signature, times or None if unreadable). Lets refresh() skip files that have not changed,
        # so polling the API does not re-open every output file.
        self._file_cache: dict[Path, tuple[tuple, Optional[list]]] = {}
        # The server runs handlers in a thread pool, and the netCDF/HDF5 libraries are not thread-safe: every
        # index update and file read goes through this lock (re-entrant, since public methods call each other).
        self._lock = threading.RLock()
        self.refresh()

    # ------------------------------------------------------------------ indexing
    def _run_dirs(self) -> dict[str, Path]:
        """Map run name -> directory.

        Run subdirectories win: stray data files next to them (for example ``<source>_grid_schema.nc``, which
        CREDIT writes into ``save_loc``) must not hide the runs. With no run subdirectories, the root itself is
        one run if it holds data files.
        """
        subruns = {d.name: d for d in sorted(self.root.iterdir()) if d.is_dir() and parse_run_init(d.name) is not None}
        if subruns:
            return subruns
        if any(p.suffix in _DATA_SUFFIXES for p in self.root.iterdir()):
            return {self.root.name: self.root}
        return {}

    def refresh(self) -> None:
        """Rebuild the file index from disk.

        Only new or changed files are opened; unchanged files are answered from a cache keyed on modification time and size.
        """
        with self._lock:
            index: dict[str, dict[int, tuple[Path, int]]] = {}
            seen: set[Path] = set()
            for run, d in self._run_dirs().items():
                index[run] = self._index_run(run, d, seen)
            self._index = index
            self._file_cache = {p: v for p, v in self._file_cache.items() if p in seen}

    @staticmethod
    def _signature(p: Path) -> tuple:
        """Cheap change detector for a data file (mtime and size; for zarr, its root and ``time`` metadata)."""

        def stat(q: Path):
            try:
                s = q.stat()
                return (s.st_mtime_ns, s.st_size)
            except OSError:
                return None

        if p.suffix == ".zarr":
            parts = (p, p / "zarr.json", p / ".zmetadata", p / "time", p / "time" / "zarr.json", p / "time" / ".zarray")
            return tuple(stat(q) for q in parts)
        return (stat(p),)

    def _file_times(self, p: Path) -> list:
        """The time values in ``p`` (cached until the file changes). Unreadable files give ``[]`` and warn once."""
        sig = self._signature(p)
        hit = self._file_cache.get(p)
        if hit is not None and hit[0] == sig:
            return hit[1] or []
        try:
            with _open(p) as ds:
                times = _read_times(ds)
        except Exception as e:  # unreadable or still being written; retried once the file changes
            logger.warning("viewer: skipping %s (cannot read its time axis: %s)", p, e)
            self._file_cache[p] = (sig, None)
            return []
        self._file_cache[p] = (sig, times)
        return times

    def _index_run(self, run: str, d: Path, seen: set[Path]) -> dict[int, tuple[Path, int]]:
        """Index the data files of one run directory.

        Args:
            run: Run name (its init time comes from the name).
            d: The run directory.
            seen: Collects every gen2 file visited, so stale cache entries can be dropped.

        Returns:
            ``{forecast hour: (file, time index)}``, in ascending hour order.
        """
        init = parse_run_init(run)
        steps: dict[int, tuple[Path, int]] = {}
        for p in sorted(d.iterdir()):
            if p.suffix not in _DATA_SUFFIXES:
                continue
            m = _RT_FILE.match(p.name)
            if m:  # realtime: forecast hour is in the file name, one step per file
                steps[int(m.group(1))] = (p, 0)
                continue
            seen.add(p)
            times = self._file_times(p)
            for i, fhr in enumerate(_hours_since(times, init)):
                steps[fhr] = (p, i)
        return dict(sorted(steps.items()))

    # ------------------------------------------------------------------ queries
    def runs(self) -> list[str]:
        """Run names, newest first.

        Returns:
            The run names currently in the index, sorted in descending order.
        """
        return sorted(self._index, reverse=True)

    def forecast_hours(self, run: str) -> list[int]:
        """Forecast hours available for a run.

        Args:
            run: Run name as returned by :meth:`runs`.

        Returns:
            The forecast hours in ascending order.

        Raises:
            KeyError: If the run is unknown.
        """
        return list(self._steps(run))

    def _steps(self, run: str) -> dict[int, tuple[Path, int]]:
        """The index for one run, refreshing once if the run is not known yet.

        Raises:
            KeyError: If the run is unknown.
        """
        with self._lock:
            if run not in self._index:
                self.refresh()
            if run not in self._index:
                raise KeyError(f"unknown run {run!r}")
            return self._index[run]

    def variables(self, run: str) -> list[dict]:
        """Plottable variables for a run.

        Read from the first file that opens; unreadable files (corrupt, or a realtime file still being written) are
        skipped with a warning. Variables with a dimension other than ``time``, ``level``, latitude or longitude that is
        longer than one are not listed.

        Args:
            run: Run name as returned by :meth:`runs`.

        Returns:
            One dict per variable with keys ``name``, ``units`` (``None`` if the file has no ``units`` attribute),
            ``long_name`` and ``levels`` (a list, or ``None`` for a 2-D variable). Empty if no file could be read.

        Raises:
            KeyError: If the run is unknown.
            ValueError: If the grid is not a regular latitude/longitude grid (for example curvilinear).
        """
        with self._lock:
            steps = self._steps(run)
            for path in dict.fromkeys(p for p, _ in steps.values()):
                try:
                    ds = _open(path)
                except Exception as e:
                    logger.warning("viewer: cannot read %s for the variable list (%s)", path, e)
                    continue
                with ds:
                    _lat_lon_names(ds)  # raises ValueError up front for curvilinear / unsupported grids
                    out = []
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
            return []

    def get_field(self, run: str, fhr: int, var: str, level=None) -> Field:
        """Read one 2-D field.

        Args:
            run: Run name as returned by :meth:`runs`.
            fhr: Forecast hour, one of :meth:`forecast_hours`.
            var: Variable name.
            level: Level value for a variable with a ``level`` dimension; ignored otherwise.

        Returns:
            A :class:`Field` oriented south-to-north with longitudes in ``[-180, 180]``.

        Raises:
            KeyError: For an unknown run, hour, variable or level (``UnreadableFileError`` if the file cannot be opened).
            ValueError: If the grid is not a regular (evenly spaced) latitude/longitude grid.
        """
        with self._lock:
            steps = self._steps(run)
            if fhr not in steps:
                self.refresh()
                steps = self._steps(run)
            if fhr not in steps:
                raise KeyError(f"forecast hour {fhr} not available for run {run!r}")
            path, tidx = steps[fhr]
            try:
                ds = _open(path)
            except Exception as e:
                raise UnreadableFileError(f"cannot read {path.name}: {e}") from e
            with ds:
                return self._read(ds, var, level, tidx)

    @staticmethod
    def _read(ds: xr.Dataset, var: str, level, tidx: int) -> Field:
        # Check the grid first: on a curvilinear grid no variable looks plottable, and "unknown variable"
        # would hide the real reason.
        """Extract one variable/level/time as a normalized :class:`Field` from an open dataset (see :meth:`get_field`)."""
        lat_name, lon_name = _lat_lon_names(ds)
        if var not in _field_vars(ds):
            raise UnknownVariableError(f"unknown variable {var!r}")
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
    """Convert a numpy scalar to a plain ``int`` (if it is integral) or ``float``, for JSON."""
    v = v.item() if hasattr(v, "item") else v
    return int(v) if isinstance(v, (int, np.integer)) or float(v).is_integer() else float(v)


def _normalize(data, lat, lon, units, long_name) -> Field:
    """Orient to south-to-north rows and wrap longitudes to ``[-180, 180)`` ascending."""
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        data = data[::-1]
    if lon.size > 2:  # a global grid that already repeats its first column at +360: drop the duplicate
        step = (lon[-1] - lon[0]) / (lon.size - 1)
        if step > 0 and abs((lon[-1] - lon[0]) - 360.0) <= _UNIFORM_TOL_CELLS * step:
            lon, data = lon[:-1], data[:, :-1]
    wrapped = ((lon + 180.0) % 360.0) - 180.0
    if lon.size > 1:
        step = (lon.max() - lon.min()) / (lon.size - 1)
        if step > 0 and (lon.max() - lon.min()) + step < 360.0 - _UNIFORM_TOL_CELLS * step:
            # Regional grid: keep an eastern edge at exactly +180 there instead of wrapping it to -180, which
            # would put that column at the far west and break the even spacing.
            wrapped = np.where(np.isclose(lon, 180.0), 180.0, wrapped)
    lon = wrapped
    order = np.argsort(lon, kind="stable")
    if not np.array_equal(order, np.arange(lon.size)):
        lon = lon[order]
        data = data[:, order]
    _require_uniform(lat, "latitude")
    _require_uniform(lon, "longitude")
    # A global grid stops one cell short of closing (e.g. -180..179.75), which leaves a hairline gap at the
    # dateline. Repeat the first column at +360 so the field closes there.
    if lon.size > 2:
        step = (lon[-1] - lon[0]) / (lon.size - 1)
        if step > 0 and abs((lon[-1] + step) - (lon[0] + 360.0)) <= _UNIFORM_TOL_CELLS * step:
            lon = np.append(lon, lon[0] + 360.0)
            data = np.concatenate([data, data[:, :1]], axis=1)
    return Field(np.ascontiguousarray(data), lat, lon, units, long_name)

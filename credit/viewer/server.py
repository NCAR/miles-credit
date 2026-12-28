"""FastAPI app that serves CREDIT forecast fields to the autumnplot-gl frontend.

Endpoints (all read-only, JSON):

* ``GET /api/runs``  -> ``{"runs": [...]}`` newest first
* ``GET /api/meta?run=R`` -> forecast hours and variables (with units / levels) for run ``R``
* ``GET /api/field?run=R&fhr=H&var=V[&level=L][&convert=true]`` -> one 2-D field as base64
  little-endian float32, south-to-north rows, with grid bounds so the page needs no guessing

The static page in ``credit/viewer/static`` is mounted at ``/``. Request handlers are plain ``def`` so FastAPI
runs the (blocking) file reads in its thread pool.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

import numpy as np

from . import derived
from .reader import ForecastStore

STATIC_DIR = Path(__file__).parent / "static"


_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
_ALLOWED_LOOPBACK_NAMES = {"localhost", "127.0.0.1", "[::1]"}


def _host_name(header: str) -> str:
    """The host part of a ``Host`` header value, without the port (``[::1]:8000`` gives ``[::1]``).

    Args:
        header: Raw header value.
    """
    header = header.strip().lower()
    if header.startswith("["):
        return header[: header.find("]") + 1]
    return header.split(":")[0]


def create_app(path, static_dir: Optional[Path] = None, host: Optional[str] = None):
    """Build the FastAPI app for the forecast output under ``path``.

    Endpoints are ``/api/runs``, ``/api/meta`` and ``/api/field`` (see the module docstring); the static page is
    mounted at ``/``.

    Args:
        path: Directory to serve (see :class:`credit.viewer.reader.ForecastStore`).
        static_dir: Directory holding the page; defaults to the packaged ``static`` folder.
        host: Address the server will bind to. For a loopback address (``127.0.0.1``, ``localhost``, ``::1``) requests
            whose ``Host`` header is not a loopback name are rejected with HTTP 400, which blocks browser
            DNS-rebinding. Any other value, or ``None``, disables the check.

    Returns:
        The configured ``FastAPI`` application; the store is available as ``app.state.store``.

    Raises:
        FileNotFoundError: If ``path`` is not a directory.
    """
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.gzip import GZipMiddleware
    from fastapi.staticfiles import StaticFiles

    store = ForecastStore(path)
    app = FastAPI(title="CREDIT forecast viewer")
    app.state.store = store
    # A 0.25 degree field is ~5.5 MB as base64 float32 JSON; compress it for the (often tunneled) trip to the browser.
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    if host in _LOOPBACK_HOSTS:
        # Bound to loopback only: refuse requests whose Host header is not a loopback name. This closes browser
        # DNS-rebinding, where a web page reaches the server through a hostname that resolves to 127.0.0.1.
        from fastapi.responses import PlainTextResponse

        @app.middleware("http")
        async def _check_host(request, call_next):
            """Reject requests whose ``Host`` header is not a loopback name (HTTP 400)."""
            if _host_name(request.headers.get("host", "")) not in _ALLOWED_LOOPBACK_NAMES:
                return PlainTextResponse("Invalid Host header", status_code=400)
            return await call_next(request)

    @app.get("/api/runs")
    def runs():
        """List the run names, newest first.

        Returns:
            ``{"runs": [...]}``.
        """
        store.refresh()
        return {"runs": store.runs()}

    @app.get("/api/meta")
    def meta(run: str):
        """Forecast hours and variables of one run.

        Args:
            run: Run name from ``/api/runs``.

        Returns:
            ``{run, forecast_hours, variables}``; each variable has ``name``, ``units``, ``units_inferred``,
            ``long_name`` and ``levels``, and derived variables such as ``wind_speed`` are included.

        Raises:
            HTTPException: 404 for an unknown run, 422 for an unsupported grid.
        """
        try:
            store.refresh()
            base = derived.fill_default_units(store.variables(run))
            return {
                "run": run,
                "forecast_hours": store.forecast_hours(run),
                "variables": base + derived.derived_variables(base),
            }
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e).strip("'\""))
        except ValueError as e:  # unsupported grid (curvilinear)
            raise HTTPException(status_code=422, detail=str(e))

    @app.get("/api/field")
    def field(
        run: str,
        fhr: int,
        var: str,
        level: Optional[float] = None,
        convert: bool = False,
    ):
        """One 2-D field as base64 little-endian float32.

        Args:
            run: Run name.
            fhr: Forecast hour.
            var: Variable name (or a derived name such as ``wind_speed``).
            level: Level value, required for 3-D variables.
            convert: Convert to display units (K to degC, Pa to hPa, geopotential to dam) where possible.

        Returns:
            ``data`` (base64), ``dtype``, ``shape`` (``[n_lat, n_lon]``, south-to-north rows), ``bounds``, ``units``,
            ``units_inferred``, ``convertible`` (whether ``convert`` would change this field), ``long_name`` and the
            finite ``min``/``max``.

        Raises:
            HTTPException: 404 for an unknown run, hour, variable or level, or an unreadable file; 422 for an
                unsupported grid.
        """
        try:
            f = derived.get_field(store, run, fhr, var, level)
        except KeyError as e:
            raise HTTPException(status_code=404, detail=str(e).strip("'\""))
        except ValueError as e:  # e.g. curvilinear grid
            raise HTTPException(status_code=422, detail=str(e))
        # Tell the page whether the convert toggle can change this field at all, so it need not re-fetch when
        # the toggle is flipped for a field with no convertible units (decided from the raw units, not `convert`).
        convertible = derived.is_convertible(f.units, var)
        if convert:
            f = derived.convert_units(f, var)
        data = f.data
        data = np.ascontiguousarray(data, dtype="<f4")
        finite = data[np.isfinite(data)]
        return {
            "status": "ok",
            "data": base64.b64encode(data.tobytes()).decode("ascii"),
            "dtype": "<f4",
            "shape": list(data.shape),
            "bounds": f.bounds,
            "units": f.units,
            "units_inferred": f.units_inferred,
            "convertible": convertible,
            "long_name": f.long_name,
            "min": float(finite.min()) if finite.size else None,
            "max": float(finite.max()) if finite.size else None,
        }

    sd = Path(static_dir) if static_dir is not None else STATIC_DIR
    if sd.is_dir():
        app.mount("/", StaticFiles(directory=sd, html=True), name="static")
    return app

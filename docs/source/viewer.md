# Forecast Viewer

`credit viewer` serves forecast output to an interactive WebGL map built on
[autumnplot-gl](https://github.com/tsupinie/autumnplot-gl) and
[MapLibre GL JS](https://maplibre.org/). Fields are drawn on the GPU in your
browser, so panning, zooming and changing opacity never go back to the server.

This is separate from the [Forecast API Server](serve.md), which runs model
inference on demand. The viewer only *reads* output that already exists.

## Quick start

```bash
pip install miles-credit[serve]          # adds uvicorn (fastapi is a core dependency)

credit rollout -c config.yml             # or: credit realtime ...
credit viewer /path/to/save_dir          # opens a server on http://localhost:8000
```

On Casper or Derecho, run the viewer on the node that holds the data and tunnel the
port to your laptop (the command prints the exact line):

```bash
ssh -L 8000:localhost:8000 <node>        # then open http://localhost:8000
```

The server binds to `127.0.0.1` by default; pass `--host 0.0.0.0` only on a network you
trust, since the viewer has no authentication.

```{warning}
**The viewer has no authentication.** On a shared login node, `127.0.0.1` is reachable by every other user
on that node, so anyone there can read the forecast directory you served. When bound to loopback (the default) the server
rejects requests whose `Host` header is not `localhost`, `127.0.0.1` or `[::1]` (HTTP 400), which blocks browser
DNS-rebinding; with `--host 0.0.0.0` that check is off. Neither stops another user on the same node. Do not serve
data that others on the machine should not see, and prefer a compute node or a node you control. If port 8000
is already taken, pick another with `--port` and check that the tunnel reaches *your* server, not someone
else's.
```

## What it reads

`PATH` is either a directory of run directories or a single run directory. If it contains run
directories (names like `20260101_0000Z`), those are the runs and any other files beside them, such as
`<source>_grid_schema.nc`, are ignored. A directory with data files and no run directories is one run, and its
forecast hours then count from the first time in the data when the init time cannot be read from the name.

| Source | Layout | Forecast hour from |
|--------|--------|--------------------|
| `credit rollout` (gen2 `ForecastWriter`) | `<PATH>/<YYYYMMDD_HHMMZ>/*.nc` or `*.zarr` | valid time minus the run's init time |
| `credit realtime` | `<PATH>/<YYYY-MM-DDTHH>Z/pred_<init>Z_<FHR>.nc` | the `FHR` in the file name |

Requirements on the data:

- A regular, evenly spaced latitude/longitude grid with 1-D `latitude`/`longitude` (or `lat`/`lon`)
  coordinates. autumnplot-gl places points assuming even spacing, so anything else would shift data on the
  map. Curvilinear grids (for example HRRR) and unevenly spaced grids (for example Gaussian latitudes) are
  rejected with a clear error (HTTP 422) instead; regrid such output to a regular grid first.
- Standard and non-standard calendars (for example `noleap`) are both handled.
- Latitude may run either direction and longitude may be 0-360 or -180..180; both are normalized, and a
  global grid that already repeats its first column at 360 is accepted. A regional grid that crosses the
  dateline (for example 170E to 170W) is not supported; one that ends exactly at 180E is.
- Variables with a `level` dimension get a level selector. Gen2 output is on model levels,
  so the selector lists level indices, not pressures. Variables with any other dimension longer than one
  (a pressure axis, ensemble members) are not offered yet.

New files are picked up while a run is still being written; reload the page or change run
to refresh the list of forecast hours. Each output file is indexed once and only re-read when it
changes, so large runs stay responsive. A gen2 file whose time axis cannot be read is skipped with a single log
warning rather than hiding the rest of the run. Realtime `pred_*` files are listed by name; one that cannot be
opened is skipped when reading the variable list, and requesting that hour returns HTTP 404. If you re-run a
forecast into the same directory, reload the page: the browser keeps fields it has already fetched.
File reads are serialized with a lock (the netCDF/HDF5 libraries are not thread-safe), so concurrent requests
queue instead of running in parallel.

## Derived fields and units

- `wind_speed` is offered when `U`/`V` (or `u_component_of_wind`/`v_component_of_wind`) exist with
  identical levels. If both naming schemes are present, `U`/`V` is used.
- `wind_speed_10m` is offered when `VAR_10U` and `VAR_10V` exist.
- "Convert units" (on by default) shows K as °C, Pa as hPa, and geopotential (`Z`, `Z500`, `geopotential`) as dam.
- The legend title shows the variable's units, for example `temperature (°C)` or `wind_speed (m s⁻¹)`.
- If a file has no `units` attribute (for example a rollout written with `output.metadata: null`), the viewer
  falls back to a small table of well-known names (`DEFAULT_UNITS` in `credit/viewer/derived.py`, e.g.
  `temperature` and `2m_temperature` in K, `surface_pressure` in Pa, `u_component_of_wind` in m s⁻¹). Units
  filled in this way are flagged `units_inferred` in the API, and the legend shows a tooltip saying so. Names
  not in the table, and accumulated fields such as precipitation and fluxes, are left unlabelled rather than
  guessed. To get exact units for everything, set `inference.output.metadata: "era5.yaml"` (or your own CF
  metadata file) in the rollout config.

MSLP and pressure-level interpolation (`credit.interp`) are not computed by the viewer.

## HTTP API

All read-only JSON; the static page is served at `/`.

| Endpoint | Returns |
|----------|---------|
| `GET /api/runs` | `{"runs": [...]}`, newest first |
| `GET /api/meta?run=R` | forecast hours and variables (`name`, `units`, `long_name`, `levels`) |
| `GET /api/field?run=R&fhr=H&var=V[&level=L][&convert=true]` | one 2-D field: base64 little-endian float32 `data`, `shape` `[n_lat, n_lon]` (south-to-north rows), `bounds`, `units`, `min`, `max` |

Notes on `/api/field`:

- A global grid is returned with one extra wrapped column (a copy of the first, at +180°), so `shape`
  is `n_lon + 1` wide and the field closes at the dateline with no gap. Regional grids are unchanged.
- Responses are gzip-compressed when the client allows it. A 0.25° field is about 5.5 MB uncompressed; how
  much gzip saves depends on the data (smooth fields shrink a lot, noisy real fields much less).
- `convertible` says whether `convert=true` would change this field (K, Pa and geopotential can be converted;
  no units, or units such as m/s, cannot). The page uses it to skip re-fetching when "Convert units" is toggled
  for a field it cannot change.
- The page keeps the most recently used fields in memory, up to about 200 MB (roughly 50 fields at 0.25°), so
  revisiting an hour or variable, replaying the loop, and changing opacity do not hit the server again. A loop
  longer than the budget re-fetches its oldest hours on each pass.

## Browser requirements

The page loads MapLibre GL JS and the basemap style from public CDNs, so the *browser*
needs internet access (the server does not). autumnplot-gl 4.1.1 is vendored under
`credit/viewer/static/vendor/autumnplot-gl/` (MIT license included). To use a different
basemap, change the `BASEMAP` constant in `credit/viewer/static/index.html`.

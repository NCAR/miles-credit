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

## Using the page

- **Header:** the NSF NCAR logo (on a white chip) and "CREDIT Viewer", plus **Copy link**, **Shortcuts**,
  **Settings** and **Layers** buttons. The circled **?** next to the title opens *About CREDIT Viewer* (what it is,
  how to cite CREDIT, code links, credits and the NSF acknowledgment); the same dialog opens from the link at the
  lower right. The page follows the NSF NCAR brand guide (Poppins, with Helvetica as the
  fallback, and the NSF NCAR blues). It uses the light theme by default; Settings can switch to dark or follow your
  system.
- **Time bar** (under the header): choose the model run, see the forecast hour (`F06`) with its valid time and a
  green/orange ready/loading dot, step or play through the hours, set the animation speed, and drag the hour slider
  (labelled in forecast hours). The valid time needs a run directory name that carries the init time.
- **Preload run:** tick it to download every forecast hour of the selected layers into the browser so playback is
  smooth. It starts at the current hour and stops at the browser cache limit (200 MB), saying so when it does.
  Changing the selection restarts it.
- **Layers:** variables are grouped by type (Temperature, Pressure, Wind, ...). Pick one shaded variable (*Fill*,
  shown with its colormap) and any number of contour overlays (*Lines*, shown with their line color). A level
  selector appears when a selected variable has levels, the list can be filtered by name, and *Hide* closes the
  panel. The panel also holds the fill opacity slider and **Coastlines and country borders** and **States and provinces** overlays (Natural Earth lines
  from jsDelivr, drawn above the fields).
- **Copy link / URL:** the address bar holds the view: `?run=...&fh=...&fill=...&lines=a,b&level=...` plus the map
  position in the hash. *Copy link* copies it. A link only applies what exists on the server it is opened on:
  unknown runs, hours and variables are ignored.
- **Map:** scale bars (miles and kilometres) at the lower right, and a legend with round tick values at the lower
  left.
- **Keyboard shortcuts** (press `?` in the page): `←`/`→` or `,`/`.` step the hour, `Space` plays or pauses,
  `Home`/`End` jump to the first or last hour, `Shift`+`←`/`→` change the model run, `[`/`]` change the speed.
- **Settings (gear button):** basemap, theme, and per layer the colormap, units, line color and contour
  interval. Choices are remembered in this browser (`localStorage`); *Reset to defaults* clears them.
- **Basemaps:** Carto Positron, Dark Matter and Voyager, OpenFreeMap Liberty and Bright, Terrain (Esri
  Shaded Relief), Topographic (OpenTopoMap), and a Plain background that needs no internet. Switch in the layers panel or in Settings.
  The fill hides much of the relief at the default opacity; lower the fill opacity to see it. If the chosen basemap does not load within 10 seconds the page switches to Plain.

## Display defaults (colormaps, ranges, contours, basemaps)

Defaults for each kind of variable live in `credit/metadata/viewer_defaults.yaml`: the colormap, display units,
value range and contour interval, matched by variable name or by the units stored in the file. To change them
without editing the package, write a YAML file with only your changes and pass it with `--styles`:

```bash
credit viewer /path/to/save_dir --styles my_styles.yaml
```

```yaml
colormaps:
  mine: ["#F1F0EE", "#42C0FF", "#0057C2", "#00357A"]     # hex colors, low to high
variable_types:
  temperature:            # change one entry; its other keys keep their defaults
    colormap: mine
    range: [-30, 30]      # in the display units
    contour_interval: 2
  radar:                  # or add a new type
    names: [refc]
    colormap: viridis
    range: [0, 70]
basemaps:
  mine: {label: "My tiles", style: "https://example.org/style.json"}
```

Your file is merged key by key into the defaults and validated at startup (unknown colormaps, a `range` with
min >= max, or a bad `default_basemap` stop the server with a clear message). A fixed `range` and
`contour_interval` apply only while a variable is shown in the style's `units`; in other units the page scales
automatically. See the comments in the YAML file for every key. `GET /api/styles` returns the merged result.

## Derived fields and units

- `wind_speed` is offered when `U`/`V` (or `u_component_of_wind`/`v_component_of_wind`) exist with
  identical levels. If both naming schemes are present, `U`/`V` is used.
- `wind_speed_10m` is offered when `VAR_10U` and `VAR_10V` exist.
- Display units follow the style defaults (K as °C, Pa as hPa, geopotential `Z`, `Z500`, `geopotential` as dam) and
  can be changed per layer in Settings: K as K, °C or °F; Pa as Pa or hPa; geopotential as m² s⁻², dam or m; wind
  speed as m s⁻¹, kt, mph or km/h. Fields with other units (or none) are shown as stored.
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
| `GET /api/meta?run=R` | `init`, forecast hours, `valid_times`, and variables (`name`, `units`, `long_name`, `levels`, `unit_options`, `style`) |
| `GET /api/styles` | the merged display defaults (colormaps, variable types, basemaps) |
| `GET /api/field?run=R&fhr=H&var=V[&level=L][&units=U][&convert=true]` | one 2-D field: base64 little-endian float32 `data`, `shape` `[n_lat, n_lon]` (south-to-north rows), `bounds`, `units`, `unit_options`, `min`, `max` |

Notes on `/api/field`:

- A global grid is returned with one extra wrapped column (a copy of the first, at +180°), so `shape`
  is `n_lon + 1` wide and the field closes at the dateline with no gap. Regional grids are unchanged.
- Responses are gzip-compressed when the client allows it. A 0.25° field is about 5.5 MB uncompressed; how
  much gzip saves depends on the data (smooth fields shrink a lot, noisy real fields much less).
- `units=U` converts to one of the field's `unit_options` (HTTP 422 otherwise); `convert=true` is the older
  switch for the default display units, and `convertible` says whether it would change the field.
- The page keeps the most recently used fields in memory, up to about 200 MB (roughly 50 fields at 0.25°), so
  revisiting an hour or variable, replaying the loop, and changing opacity do not hit the server again. A loop
  longer than the budget re-fetches its oldest hours on each pass.

## Browser requirements

The page loads MapLibre GL JS, the Poppins font and the basemap style from public CDNs, so the *browser*
needs internet access (the server does not); with the Plain basemap and no font access the page still works,
using Helvetica. autumnplot-gl 4.1.1 is vendored under
`credit/viewer/static/vendor/autumnplot-gl/` (MIT license included). To add a
basemap, list it under `basemaps:` in a `--styles` file (see above).

## Acknowledgment

The page carries the NSF NCAR logo (used as supplied; it has to stay locked up with the NSF mark) and the required
NSF acknowledgment statement, in the *About CREDIT Viewer* dialog (the **?** button, or the link at the lower right).
Please keep both when you adapt the page. The logo file is `credit/viewer/static/img/NSF-NCAR_Logo_Color_RGB.png`;
it is the full-color logo, shown on a white chip so it keeps its brand colors on the Dark Blue header.

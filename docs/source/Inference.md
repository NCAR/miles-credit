# Prediction Rollouts

:::{note}
This page covers both generations of the inference pipeline. Gen2 (current) is described
first — the commands are `credit rollout`, `credit realtime`, and `credit submit --mode rollout`.
If you trained with the gen1 trainer (`trainer.type: era5` / `era5-gen1`), skip ahead to
[Gen1 (Legacy) Rollouts](#gen1-legacy-rollouts) — that section covers Prediction Ingredients,
`credit_rollout_realtime`, `credit_gfs_init`, and the mean/std scaler files.
:::

## Gen2 (Current) Inference

If you trained with `trainer.type: era5-gen2`, use the Gen2 rollout commands below.
The same YAML config used for training drives inference — no separate rollout config is needed.

`credit rollout` steps the model forward from a schedule of initial conditions --
drawn from any configured source (e.g. historical ERA5 reanalysis or an operational
feed like GFS) -- and writes one NetCDF file per forecast:

```bash
credit rollout -c my_experiment.yml
```

The `inference:` block in your config controls which init times are run and where
output goes (see `config/gen_2/examples/example-end-to-end.yml` for a fully
annotated version):

```yaml
inference:
  run_mode: batch                   # batch (many init times) | single (one init time)
  mode: ddp                         # none | ddp | fsdp
  save_forecast: '/glade/derecho/scratch/$USER/CREDIT_runs/my_run/rollout'
  # noise_scale: 0.0                # optional, SDL ensemble models only (see below)

  # Wholesale-replaces the top-level data: block for inference only (the
  # training config's ERA5 source is untouched). Here it points initial
  # conditions at GFS instead of ERA5 -- useful for realtime/operational
  # rollouts initialized from a fresh GFS analysis or forecast.
  data:
    source:
      GFS:
        dataset_type: "gfs"
        system: "gfs"                # "gfs" (operational forecast) | "gdas" (analysis)
        mode: "remote"                # "remote" (public GCS bucket) | "local" (downloaded files)
        level_type: "model"           # "model" (pfull indices) | "pressure" (hPa values)
        levels: [1, 10, 30, 60, 90, 127]   # selected from the 127 available model levels
        check_availability: true      # drop init times with missing GFS files instead of failing
        variables:
          prognostic:
            vars_3D: [tmp, ugrd, vgrd, spfh]
            vars_2D: [pressfc, tmp2m]
          dynamic_forcing: null
          static:
            vars_2D: [land, orog]
          diagnostic: null
    timestep: "6h"
    # start_datetime/end_datetime are omitted -- the init-time schedule from
    # batch_forecast/single_forecast below supplies the dates.

  # Rollout has no truth data, so the training postblock chain's
  # y_target_processed twin cannot run. Give inference its own chain:
  # same blocks minus the target twin, with scaler settings matching training.
  postblocks:
    per_step:
      reconstruct:
        type: reconstruct
      scaler:
        type: bridgescaler_transform
        args:
          scaler_path: '/path/to/bridgescaler_pre.json'
          variables: []
          spatial_variables: ['ERA5/prognostic/2d/SP']
          method: inverse_transform

  batch_forecast:                   # used when run_mode: batch
    forecast_length: "10d"          # total forecast duration per init time
    first_init_date: "2020-01-01"   # first init time (within the data date range)
    last_init_date: "2020-01-10"    # last init time
    init_interval: "12h"            # spacing between init times

  single_forecast:                  # used when run_mode: single
    forecast_length: "10d"
    start_datetime: "2020-06-01T00:00Z"

  output:
    format: netcdf                  # netcdf | zarr
    output_interval: null           # write every step (null) or only multiples, e.g. "24h"
    group_by: day                   # null (one file per step) | day | month | year | full
    variables: null                 # null = save everything; or a list of y_processed keys,
                                    # each optionally with a `levels:` subset for 3D variables
    metadata: "era5.yaml"           # CF attribute metadata YAML (null = no attributes)
    encoding:                       # NetCDF encoding; per-variable overrides allowed
      dtype: float32
      zlib: true
      complevel: 4
    max_pending: null               # cap on in-flight async writes (null = auto)
```

Key behaviors:

- **`run_mode`** selects `batch` (a schedule of init times from `batch_forecast`)
  or `single` (one init time from `single_forecast.start_datetime`). The CLI flags
  `--run-mode`, `--init-time`, `--save-dir`, and `-m/--mode` override the corresponding
  config entries; `--init-time` implies `run_mode: single` (combining it with
  `--run-mode batch` is an error). `--init-time` takes a naive UTC ISO 8601 time such as
  `2020-06-01T00`; a `Z`/`+00:00` suffix is accepted, other offsets are rejected.
- **`mode`** is the distributed backend (`none` | `ddp` | `fsdp`), independent of
  `run_mode`. `ddp`/`fsdp` need one process per GPU from a launcher (`torchrun` or
  `mpiexec`); a plain `credit rollout` is a single process, so pass `-m none` to run a
  config whose `mode` is `ddp` without one.
- **`noise_scale`** (optional) multiplies the learned noise amplitude of every
  Stochastic Decomposition Layer in an SDL ensemble model before the rollout:
  `0.0` gives the deterministic mean member, and leaving it unset (or `1.0`) keeps
  the trained amplitude. `--noise-scale` overrides it when running
  `rollout_gen2.py` directly. Models without SDL layers ignore it and log a warning.
- **`inference.data` / `inference.preblocks` / `inference.postblocks`** (each
  optional) wholesale-replace the matching top-level block for rollout only —
  training is unaffected. A present block must be complete on its own (it is a
  replacement, not a merge). `start_datetime`/`end_datetime` may be omitted from
  `inference.data`; the init-time schedule supplies the dates.
- **`output.output_interval`** subsamples in time: only steps whose forecast hour
  is a multiple of the interval are written.
- **`output.group_by`** controls file granularity. Output lands in
  `save_forecast/<YYYYMMDD_HHMMZ>/` (one subdirectory per init time), containing
  e.g. one file per day (`2020-06-01.nc`), per month, per year, or per run
  (`full.nc`); `null` writes one file per step.
- **`output.variables`** filters what is saved. Each entry names a `y_processed`
  key (`source/type/dim/varname`); 3D entries may add `levels:` to subset model
  levels.

### Realtime forecast from a single init time

`credit realtime` runs one forecast from a user-specified initialisation time,
writing output as it steps (useful for operational or near-realtime use).
Note: unlike `credit rollout`, the realtime entrypoint is configured through the
`predict:` block (`predict.mode`, `predict.save_forecast`,
`predict.realtime.*`), not `inference:`.

```bash
credit realtime -c my_experiment.yml \
    --init-time 2024-01-15T00 \
    --steps 40
```

`--steps 40` = 40 × 6 h = 10-day forecast. Output lands in `predict.save_forecast`.

To override the output directory:

```bash
credit realtime -c config.yml --init-time 2024-06-01T12 --steps 40 \
    --save-dir /tmp/test_forecast
```

### Quick sanity-check after training

The fastest way to verify a freshly trained model produces sensible output:

```bash
# Plot 2m temperature in physical units (Kelvin) — recommended starting point
credit plot -c my_experiment.yml --field VAR_2T --denorm

# Multiple fields at once
credit plot -c my_experiment.yml --field VAR_2T SP --denorm

# 3D variable: temperature at level index 5 (pressure-level ordering)
credit plot -c my_experiment.yml --field temperature --level 5 --denorm

# Point at a specific checkpoint or date
credit plot -c my_experiment.yml --field VAR_2T \
    --checkpoint /glade/derecho/scratch/$USER/CREDIT_runs/my_run/checkpoint.pt \
    --sample-date 2020-06-15T00 --denorm
```

Each PNG is saved to `<save_loc>/plots/` and shows **truth | prediction | difference**
as a global map.

`--denorm` converts outputs from normalised (σ) units to physical units by running the
inverse scaler (and any `exp_transform`/`square_transform`) from your config's
`postblocks.per_step` — e.g. Kelvin for temperature, Pascals for surface pressure. A config
that normalizes with the `era5_normalizer` preblock is inverted from its `mean_path`/`std_path`
files instead. Don't add an inverse scaler to `postblocks.per_step` only for plotting: that is
also the training chain, and it changes what the loss scores.
Without `--denorm` the colourbar is in standard-deviation units, which is useful for
diagnosing normalisation issues but harder to interpret at a glance.

`--field` takes the variable names from your `data.source` config (so `2m_temperature`
if that is what your config calls it), or the full key such as `ERA5/prognostic/2d/VAR_2T`.
This works for any data source, with or without `--denorm`. A name that is not found prints
the list of available fields, and a short name shared by two sources asks for the full key.

**What to look for:**

| Symptom | Likely cause |
|---------|-------------|
| Loss > 100 or NaN | Normalisation broken — check `scaler_path` in the scaler pre/postblocks |
| Prediction is uniform (no structure) | Too few epochs or learning rate too high |
| Tiling / grid artefacts in prediction | Normal at early epochs for window-based models; disappears with training |
| Difference panel is smooth and small | Training is going well |

### NCAR data paths

The built-in Gen2 configs already point to the shared ERA5 archive at
`/glade/campaign/cisl/aiml/ksha/CREDIT_data/` and the shared metadata at
`/glade/u/home/akn7/miles-credit/credit/metadata/era5.yaml`.
No path edits are needed for NCAR users.

---

## Gen1 (Legacy) Rollouts

If you trained with the gen1 trainer (`trainer.type: era5` / `era5-gen1`), use the sections below.

### Prediction Ingredients
Before beginning rollouts of a CREDIT model, you will need the following ingredients/files 
available on your machine.
1. 🌎 Initial conditions for upper air and surface variables in Zarr format. If running processed ERA5 
on Derecho or Casper, you can access the processed files at 
`/glade/campaign/cisl/aiml/credit/era5_zarr/`. The `y_TOTAL*.zarr` and `SixHourly_y_TOTAL*.zarr` 
are at 0.28 degree grid spacing, and `SixHourly_y_ONEdeg*.zarr` for 1 degree data.
2. 🌞 Dynamic forcing files covering the full period of prediction. In the current CREDIT models, the 
only dynamic forcing variable is top-of-atmosphere shortwave irradiance. Pre-calculated solar 
irradiance values integrated over 1 and 6 hour periods are available on Derecho/Casper at 
`/glade/campaign/cisl/aiml/credit/credit_solar_nc_6h_0.25deg` and `credit_solar_nc_1h_0.25deg`. You
can calculate top of atmosphere solar irradiance for any grid and integration time period with
`credit_calc_global_solar`. If you plan to issue regular predictions, we recommend
pre-computing solar irradiance values for a given year of inference rather than calculating on the fly.
3. ⛰️ Static forcing files with and without normalization. These forcing files include elements like
terrain height, land-sea mask, and land-use type. Static forcing files for the initial CREDIT models
are currently archived at `/glade/campaign/cisl/aiml/credit/static_scalers/`. `static_norm_old.nc` has normalized
terrain height and land sea mask, while unnormalized values are in `LSM_static_variables_ERA5_zhght.nc`.
The unnormalized values are needed for interpolation to pressure and height levels.
4. Files containing the mean and standard deviation scaling values for each variable. Currently,
CREDIT uses values stored in netCDF files. These are currently stored on Derecho in
`/glade/campaign/cisl/aiml/credit/static_scalers/`. The appropriate files to use are `mean_6h_1979_2018_16lev_0.25deg.nc`
for the mean and `std_residual_6h_1979_2018_16lev_0.25deg.nc` for the combined standard deviation of
each variable and the standard deviation of the temporal residual.

### Realtime Rollouts
The goal of realtime inference is to launch model forecasts from GFS, GEFS, or ERA5 initial conditions.
The `predict` section of your configuration file should contain the following fields:
```yaml
predict:
  mode: none
  realtime:
    forecast_start_time: "2025-04-14 12:00:00" # change to your init date
    forecast_end_time: "2025-04-24 12:00:00" # Should be sometime after init date
    forecast_timestep: "6h" # Needs to contain h for hours and should match 1 or 6 hour model.
  initial_condition_path: "/path/to/gfs_init/" # change 
  static_fields: "/path/to/CREDIT_data/LSM_static_variables_ERA5_zhght.nc" # Static forcing file.
  metadata: '/path/to/miles-credit/credit/metadata/era5.yaml' # Path to metadata for output
  save_forecast: '/path/to/wxformer_6h_test/' # path to save forecast data
```
If you want to use GFS initial conditions, run `python applications/gfs_init.py -c <config file>`.
It will download fields from a GFS initial condition on model levels, which are archived for the past 10 days
on the NOAA [NOMADS](https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod/) server. GDAS Analyses and
GFS initial timesteps on model levels are also available on 
[Google Cloud](https://console.cloud.google.com/marketplace/product/noaa-public/gfs) back to 2021.
The `credit_gfs_init` program regrids the data onto the appropriate CREDIT grid and interpolates in
the vertical from the GFS to selected CREDIT ERA5 hybrid sigma-pressure levels.

:::{important}                                                                          
`credit_gfs_init` requires xesmf, which depends on the [ESMF](https://github.com/esmf-org/esmf) suite 
and cannot be installed from PyPI. The easist way to install xesmf without messing up your CREDIT
environment is to run `conda install -c conda-forge esmf esmpy` then `pip install xesmf` after building
your CREDIT environment first. 
:::

If you want to launch ensemble rollouts, you can use `credit_gefs_init` to convert raw GEFS cube sphere data
to grids for CREDIT models. GEFS surface pressure sits on the GEFS terrain; pass `--target_phis` (a netCDF file
with the destination model's surface geopotential, e.g. the CAM statics file with `PHIS`) to move it to the
destination model's terrain with the hypsometric equation. This needs `zh` in `--variables` and matters most over
mountains, where the two terrains can differ by hundreds of meters.

Realtime rollouts are handled by `credit_rollout_realtime`. Update the paths in the 
data section of the config file to point to the GFS initial conditions zarr file. `credit_rollout_realtime`
only outputs one forecast at a time.

### Rollout to netCDF for ERA5 initiated forecasts
`credit rollout` generates forecasts for many initialization times using processed ERA5 data as
initial conditions. It supports deterministic and ensemble rollouts, serial and parallel modes,
single and multi-node execution.

Add the following section to your config file:

```yaml
predict:
    mode: none
    forecasts:
        type: "custom"       # keep it as "custom"
        start_year: 2020     # year of the first initialization (where rollout will start)
        start_month: 1       # month of the first initialization
        start_day: 1         # day of the first initialization
        start_hours: [0, 12] # hour-of-day for each initialization, 0 for 00Z, 12 for 12Z
        duration: 32         # number of days to initialize, starting from the (year, mon, day) above
                             # duration should be divisible by the number of GPUs
                             # (e.g., duration: 384 for 365-day rollout using 32 GPUs)
        days: 10             # forecast lead time as days (1 means 24-hour forecast)
    ensemble_size: 1         # set > 1 to save ensemble members to NetCDF
```

#### Running locally

```bash
# Rollout using the inference: settings from the config
credit rollout -c config.yml

# Single process, even if the config sets inference.mode: ddp
credit rollout -c config.yml -m none

# Multi-GPU on a single node (one process per GPU via torchrun)
torchrun --standalone --nproc-per-node=4 -m credit.applications.rollout_gen2 -c config.yml
```

On Casper/Derecho, `credit submit --mode rollout` (below) generates this launch for you.

#### Submitting PBS jobs

Use `credit submit` to submit rollout jobs to the cluster. `--mode rollout` switches from
training submission to rollout submission (rollout jobs are independent — no afterok chain).

```bash
# Submit a rollout job on Casper
credit submit --cluster casper -c config.yml --mode rollout

# Set GPU count at submission time
credit submit --cluster casper -c config.yml --mode rollout --gpus 1

# Dry run — inspect the PBS script before submitting
credit submit --cluster casper -c config.yml --mode rollout --dry-run
```

`--jobs N` submits N parallel PBS rollout jobs, but per-job init-time subsetting is not yet
implemented for gen2 configs: each job currently runs the full set of init times, so `N > 1`
submits N redundant copies rather than splitting the work. Leave it at the default (`--jobs 1`)
for now. Ensemble rollout (`ensemble_size` / `--ensemble-size`) is not yet supported for gen2.

#### Multi-node rollout (MPI)

For MPI-enabled PyTorch installations:

```bash
nodes=( $( cat $PBS_NODEFILE ) )
head_node=${nodes[0]}
head_node_ip=$(ssh $head_node hostname -i | awk '{print $1}')
export NUM_RANKS=32
MASTER_ADDR=$head_node_ip
MASTER_PORT=1234
mpiexec -n $NUM_RANKS -ppn 4 --cpu-bind none python applications/rollout_gen2.py -c config.yml
```

### Interpolation to constant pressure and height above ground levels
Both `credit_rollout_realtime` and `credit_rollout_to_netcdf` support vertical interpolation to constant
pressure and constant height above ground level (AGL) levels from the hybrid sigma-pressure levels
used by most models in CREDIT. To enable interpolation, add the following lines to your config
file in the predict section

```yaml
data:
  level_ids: [10, 30, 40, 50, 60, 70, 80, 90, 95, 100, 105, 110, 120, 130, 136, 137]
predict:
  interp_pressure:
    pressure_levels: [300.0, 500.0, 850.0, 925.0] # in hPa
    height_levels: [100.0, 500.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0] # in meters
```
More configuration options are listed in `full_state_pressure_interpolation` in `credit/interp.py`
and can be set from the config file in the interp_pressure section. The interpolation routine
interpolates to pressure levels using approximately the same approach as ECMWF, although results
will not be exactly the same due to slight numerical and implementation differences. The routine
also calculates pressure and geopotential on all levels. Mean sea level pressure is also calculated
in this routine. 

### Saving compressed and chunked netCDF files
By default, the rollout scripts will save uncompressed netCDF files. These can grow to be quite
large if you are producing a lot of forecasts and are saving all the fields. Space can be saved
greatly by turning on netCDF compression and setting chunks that align with your preferred access
pattern. Encoding options like the ones below go into the config file. 

```yaml
model:
    # crossformer example
    type: "crossformer"
    frames: 1                         # number of input states (default: 1)
    image_height: &height 640         # number of latitude grids (default: 640)
    image_width: &width 1280          # number of longitude grids (default: 1280)
    levels: &levels 16                # number of upper-air variable levels (default: 15)
    channels: 4                       # upper-air variable channels
predict:
  ua_var_encoding:
    zlib: True # turns on zlib compression.
    complevel: 1 # ranges from 1 to 9. 1 is faster with a lower compression ratio, 9 is slower.
    shuffle: True
    chunksizes: [1, *levels, *height, *width]

  pressure_var_encoding:
    zlib: True
    complevel: 1
    shuffle: True
    chunksizes: [ 1, 4, *height, *width] # second dim should match number of interp pres. levels
    
  height_var_encoding:
    zlib: True
    complevel: 1
    shuffle: True
    chunksizes: [ 1, 8, *height, *width] # second dim should match number of interp height levels

  surface_var_encoding:
    zlib: true
    complevel: 1
    shuffle: True
    chunksizes: [1, *height, *width]
```

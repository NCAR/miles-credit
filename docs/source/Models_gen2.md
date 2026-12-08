# Models

CREDIT models are neural networks that take the atmosphere (or ocean/climate)
state at one time and predict the state one step later. Running the model
repeatedly on its own output produces a forecast or a long climate simulation.
Every model is selected purely by a `model.type` key in the config, so switching
architectures is a one-line change.

This page describes the current **Generation 2** models in plain terms —
what each one does, the major changes from the CREDIT v1 (arXiv 2024) release,
and an annotated example config. For the exact constructor arguments, follow the
AutoAPI link in each section.

More architectures (Aurora, Pangu-Weather, GraphCast, FourCastNet, SFNO, U-Net, and others) are available in
the companion [credit-zoo](https://github.com/NCAR/credit-zoo) package; see
[More models: credit-zoo](#more-models-credit-zoo) for how to use them.

## How variables become model channels

All CREDIT models share one convention that is worth understanding before
reading any config. The nested variable dictionary from the dataset is flattened
into a single tensor whose **channels** are grouped by role, and the config tells
the model how many channels fall into each group:

| Config key | Meaning | Example variables |
|---|---|---|
| `channels` | 3D (upper-air) prognostic variables — predicted *and* fed back | wind `u`/`v`, temperature `T`, humidity `q` |
| `surface_channels` | 2D (single-level) prognostic variables | surface pressure, 2 m temperature |
| `input_only_channels` | forcings and static fields the model reads but never predicts | solar radiation, land–sea mask, terrain |
| `output_only_channels` | diagnostic variables the model predicts but is never given | precipitation, top-of-atmosphere fluxes |
| `levels` | number of vertical levels for each 3D variable | 18, 32, 137, … |
| `frames` | number of input time steps handed to the model at once | usually 1 |
| `image_height` / `image_width` | latitude × longitude grid size | 181 × 360 for 1° ERA5 |

A 3D variable contributes `levels` channels; a 2D variable contributes one. The
totals must match the data — `credit check` verifies this for you, so run it
before training. Or use [WXFormer-Simple](#wxformer-simple)
(`type: wxformer_simple`), which measures all of these from the data and needs
none of them in the config.

Two more concepts recur in every architecture:

- **Boundary padding (`padding_conf`)** — the Earth has no edges, but a grid
  does. `mode: earth` wraps longitude around the dateline and reflects across
  the poles so the model sees a seamless globe instead of hard borders. The pad
  widths (`pad_lat`, `pad_lon`) are also chosen so the padded grid divides
  cleanly through every downsampling stage (see the comments in
  `config/gen_2/examples/example-v2026.2.yml`).
- **Postblocks do the physics** — the network predicts normalized values; the
  conversion back to physical units, conservation of mass/energy, and derived
  diagnostics all happen *after* the model in the postblock chain (see
  [Postblocks](postblocks_gen2.md)), not inside the network. This is a
  deliberate Gen 2 separation: the same backbone can be trained with or without
  physics constraints just by editing the config.

---

## WXFormer

**AutoAPI:** {py:obj}`credit.models.wxformer.crossformer.CrossFormer`

**Config type:** `wxformer_base` (`wxformer` is kept as a backward-compatibility alias; prefer `wxformer_base` in new configs, since plain `wxformer` is ambiguous now that `wxformer_column` and `cubed_wxformer` also exist)

WXFormer is the flagship MILES/NCAR model. It is a hierarchical
**encoder–decoder** built on the **CrossFormer** attention backbone:

- The **encoder** looks at the map at several resolutions at once. Its
  cross-scale attention mixes information from both nearby grid cells (local
  windows) and far-away ones (a strided *global* window), so a single layer can
  relate, say, a developing storm to the large-scale flow steering it. Four
  stages progressively coarsen the grid while widening the feature dimension
  (`dim`), like zooming out on a weather map while tracking more per location.
- The **decoder** rebuilds the full-resolution field, using **U-Net-style skip
  connections** so fine detail captured early is not lost during the coarsening.

The model predicts the state at step *i+1* from step *i*. The default cadence in
the reference configs is one to six hours.

### What changed from CREDIT v1

The architecture is the same CrossFormer lineage as Schreck et al. (2024), but
the Gen 2 version adds several robustness and quality improvements, all
controlled from the config:

- **Spherical boundary padding** (`padding_conf: {mode: earth}`) removes the
  artificial seams at the dateline and poles that a plain grid introduces.
- **Checkerboard-free upsampling** (`upsample_with_ps: True`) replaces plain
  transposed convolutions with *pixel shuffle* initialized via ICNR (Initialized
  Convolution with No Resizing artifacts — an initialization scheme for
  pixel-shuffle upsampling that avoids checkerboard artifacts), eliminating the
  grid-scale "checkerboard" artifacts those layers are prone to. A final light
  bilinear resize (`interp: True`) further suppresses any residual pattern and
  lands the output exactly on the target grid.
- **Spectral normalization** (`use_spectral_norm: True`) caps the amplification
  each layer can apply, which stabilizes long autoregressive rollouts.
- **Explicit variable typing** — the four channel counts above let the model
  treat forcings, statics, prognostics, and diagnostics correctly instead of
  lumping them together.
- **Physics moved to postblocks** — conservation and diagnostics are now
  composable postblock stages rather than being hard-wired into the model.

### WXFormerColumn

**AutoAPI:** {py:obj}`credit.models.wxformer.wxformer_column.WXFormerColumn` &nbsp;·&nbsp; **Config type:** `wxformer_column` (formerly `nextgen_wxformer`, still accepted as an alias)

An experimental next-generation variant keeps the same CrossFormer U-Net but
adds three physically motivated pieces:

- a **spectral graph-neural-network bottleneck** that gives every location direct
  access to a small set of global modes (`num_spectral_nodes`) — a learned analog
  of teleconnections, so distant regions can influence each other in one step;
- **column attention**, which couples the vertical levels at each grid point so
  the model reasons about the atmospheric column as a whole;
- **pressure-level embeddings** that tell the network which vertical level each
  channel belongs to.

It accepts the same core arguments as WXFormer plus `num_spectral_nodes`,
`col_attn_heads`, and `col_attn_stride` (set `col_attn_stride: 8` on large grids
like 640×1280 to keep attention memory bounded). It is also the model family
that supports native tensor parallelism (`trainer.parallelism.tensor > 1`).

### CubedWXFormer (cubed-sphere grid)

**AutoAPI:** {py:obj}`credit.models.wxformer.cubed_wxformer.CubedWXFormer` &nbsp;·&nbsp; **Config type:** `cubed_wxformer`

WXFormer rebuilt to run on a CESM cubed-sphere spectral-element (SE) grid instead
of lat/lon. The cubed sphere has near-uniform resolution and no polar
singularity, where a 0.25° lat/lon grid heavily oversamples the poles.

- **Data flow.** A `tripole_to_se` preblock regrids lat/lon inputs onto the SE
  columns; inside the model the columns are scattered into six cube faces, each
  face is encoded by a CrossFormer stage, the faces exchange information through
  cross-face attention, and the result is gathered back to SE columns. A
  `se_to_latlon` postblock maps predictions back to lat/lon for verification.
- **Halo exchange.** Before encoding, each face is padded with *ghost cells*
  taken from its neighboring faces, so the encoder sees continuous data across
  face seams. With `halo_geometry: scrip` (the default) ghost cells are placed
  from the grid's real node coordinates, read from the SE grid's SCRIP file
  (`scrip_path`); `halo_geometry: linear` needs no SCRIP file but places them
  less accurately. `halo_size: 0` turns the halo off.
- **Static files.** `se_index_path` (SE → cube reindex), `adjacency_path`
  (face adjacency; auto-detected next to `se_index_path` when omitted) and
  `scrip_path`. For ne120 the first two live in credit-mesaclip under
  `mesaclip/static/`, and the SCRIP file ships with CESM inputdata
  (`share/scripgrids/ne120np4_pentagons_100310.nc`). `credit check` reports a
  missing `scrip_path`.
- **Column attention.** `use_column_attn: true` adds the same level embeddings,
  column attention and spectral bottleneck as WXFormerColumn.
- **Grids.** The face size is read from `se_index`, so uniform `neXXnp4` grids
  other than ne120 work, but each side of the halo padding must be less than half
  a face. On coarse grids such as ne30, use smaller attention windows (e.g.
  `local_window_size: 3`, `global_window_size: 3`). Stretched and regionally
  refined grids are not supported.

A complete config is in `config/gen_2/examples/wxformer_cubesphere_next_wb2.yml`.
The design notes, including the full list of grid requirements, are in
[`credit/models/wxformer/wxformer_family.md`](https://github.com/NCAR/miles-credit/blob/main/credit/models/wxformer/wxformer_family.md).

### Example config with pointers

```yaml
model:
  type: "wxformer_base"
  frames: 1               # one input time step

  # --- Grid and channel layout (must match the data) ---
  image_height: 181       # latitude cells (1° ERA5)
  image_width: 360        # longitude cells
  levels: 18              # vertical levels per 3D variable
  channels: 4             # 3D prognostic: u, v, T, q
  surface_channels: 4     # 2D prognostic: SP, 2T, 10U, 10V
  input_only_channels: 4  # dynamic forcing (2) + static (2)
  output_only_channels: 8 # diagnostics the model outputs but never sees as input

  # --- Model capacity: the main knob for size vs. skill vs. cost ---
  dim: [32, 64, 128, 256] # feature width per encoder stage; MUST be a pyramid
                          # (dim[0] has to divide dim[-1] // 8, or it won't build)
  depth: [2, 2, 8, 2]     # number of transformer blocks per stage

  # --- Attention windows (see the divisibility note below) ---
  global_window_size: [8, 4, 2, 1]  # long-range attention stride per stage
  local_window_size: 4              # short-range window (shared across stages)
  cross_embed_kernel_sizes:         # multi-scale patch kernels per stage
    - [4, 8, 16, 32]
    - [2, 4]
    - [2, 4]
    - [2, 4]
  cross_embed_strides: [2, 2, 2, 2] # downsampling factor per stage

  # --- Gen 2 quality/robustness switches ---
  interp: True            # final bilinear resize; mild low-pass, exact grid match
  use_spectral_norm: True # stabilizes long rollouts
  upsample_with_ps: True  # pixel-shuffle decoder; avoids checkerboard artifacts

  # --- Spherical padding: no seams, and keeps stage grids divisible ---
  padding_conf:
    activate: True
    mode: earth           # wrap longitude, reflect across poles
    pad_lat: [37, 38]     # 181 + 37 + 38 = 256 → stage heights 128, 64, 32, 16
    pad_lon: [12, 12]     # 360 + 12 + 12 = 384 → stage widths 192, 96, 48, 24
                          # every stage divisible by local_window_size (4) and
                          # that stage's global_window_size ([8, 4, 2, 1])
```

**The parameters that matter most:**

- **Channel counts** (`channels`, `surface_channels`, `input_only_channels`,
  `output_only_channels`, `levels`) — these *must* equal what the data provides.
  This is the most common source of "it won't start" errors; `credit check`
  catches them.
- **`dim` / `depth`** — your main lever for model size. Bigger = more skill but
  more memory and slower. `dim` must be a **pyramid** (each stage no smaller than
  the last, and `dim[0]` divides `dim[-1] // 8`).
- **Window sizes and padding divisibility** — after four stride-2 downsamples,
  every stage's height and width must be divisible by both `local_window_size`
  and that stage's `global_window_size`. The `pad_lat`/`pad_lon` values are
  chosen to guarantee this (see the arithmetic comments in the example above and
  in `config/gen_2/examples/example-v2026.2.yml`). If you
  change the grid, re-check the math or `credit check` will flag it.
- **`padding_conf.mode: earth`** — keep this on for global models; it is the
  difference between a seamless globe and visible artifacts at the edges.
- **`padding_conf.refresh_lon_halo`** (optional, off by default) — the earth
  padding copies `pad_lon` columns once, at the input, and every convolution
  then zero-pads the outer edge of the padded grid. Through the strided layers,
  windowed attention and decoder that contamination reaches about 150–160
  full-resolution columns inward, leaving a seam at the first/last column (0° E
  on ERA5) that grows in rollouts. `refresh_lon_halo: true` rebuilds the
  longitude halo from the real columns before every cross-embed layer, 3×3
  conv and attention block. It adds no parameters (forward pre-hooks), so
  checkpoints load unchanged. Needs `mode: earth`, a symmetric `pad_lon`, and
  `pad_lon` and `image_width` divisible by the product of
  `cross_embed_strides` (times `patch_width` with the cube embedding); not
  compatible with domain parallelism. An omitted `pad_lon` means the
  `TensorPadding` default of 40 columns, which no stride-2 WXFormer can
  refresh, so set it explicitly. The 1° example above cannot turn it on:
  with strides `[2, 2, 2, 2]` the width must be a multiple of 16, and 360 is
  not.
- **`padding_conf.pole_flip_vars` / `pole_flip_offsets`** (optional) — the
  pole padding reflects the rows nearest each pole with a 180° shift, but the
  eastward and northward wind components reverse sign across the pole. List
  the vector components in `pole_flip_vars` (e.g.
  `ERA5/prognostic/3d/u_component_of_wind` and
  `ERA5/prognostic/3d/v_component_of_wind`) to
  negate them in the pole rows. Because the flip acts on normalized inputs,
  `pole_flip_offsets: auto` (the default) applies z → −z − 2μ/σ with μ, σ from
  the input scaler; give an explicit dict for non-standardizing scalers.

  A 0.25° ERA5 example that passes `credit check` (the geometry of
  `config/gen_2/examples/wxformer_era5_025deg_6hr.yml`):

  ```yaml
  model:
    type: wxformer_base
    image_height: 721
    image_width: 1440                  # 1440 / 16 = 90
    cross_embed_strides: [2, 2, 2, 2]  # longitude downsampling 2*2*2*2 = 16
    global_window_size: [10, 5, 2, 1]
    local_window_size: 10
    padding_conf:
      activate: True
      mode: earth
      pad_lat: [40, 40]
      pad_lon: [80, 80]                # 80 / 16 = 5 halo columns at the coarsest stage
      refresh_lon_halo: true
      pole_flip_vars:
        - ERA5/prognostic/3d/u_component_of_wind
        - ERA5/prognostic/3d/v_component_of_wind
      pole_flip_offsets: auto          # needs an input bridgescaler_transform; else give offsets
  ```

WXFormer also has ensemble and diffusion variants that reuse this backbone —
`crossformer-ensemble` (noise-injection ensembles) and `crossformer-diffusion`
(a score/diffusion model). See [Ensemble Training](Ensembles.md).

### WXFormer-Simple

**AutoAPI:** {py:obj}`credit.models.wxformer.wxformer_simple.WXFormerSimple` &nbsp;·&nbsp; **Config type:** `wxformer_simple`

The same CrossFormer U-Net as WXFormer, minus every config key that repeats what
the `data:` block already says. You give only the architecture; the model
measures the rest from the first preprocessed batch:

| Measured | From |
|---|---|
| input channels, `frames` | the concatenated input `x` (`B, C, T, H, W`) |
| output channels | the concatenated target `y` |
| grid height and width | the last two dimensions of `x` |
| boundary padding | the smallest pad that makes the padded grid a multiple of `lcm` over stages *k* of `2^(k+1) × lcm(local_window_size, global_window_size / 2^k)` |

`credit train` builds the model from one real sample right after creating it,
before compiling, wrapping it for DDP/FSDP2, creating the optimizer, or taking
the EMA snapshot. Every rank uses the same seed, so every rank gets identical
weights. Calling the model on a batch in a notebook builds it too, but then set
`output_channels` (the model cannot tell from the input alone how much to
predict), or call `model.materialize(x, y)`.

The resolved hyperparameters, including every default and every measured value,
are written to **`save_loc/model_hparams.yml`**. Rollout and `credit plot`
rebuild the model from that file rather than from the config. Later edits to the
config or to this model's defaults therefore cannot silently change a trained
model; if the config's model block differs, a warning lists the differences and
the saved values are used. Keep `model_hparams.yml` next to the checkpoint when
you copy a run.

Every architecture setting is a single number. The four encoder stages are
derived from it: each stage halves the grid (stride 2, fixed) and doubles the
channels, which is what the decoder's skip connections need.

| Setting (default) | Stage *k* = 0, 1, 2, 3 |
|---|---|
| `dim` (64) | `dim × 2^k` → 64, 128, 256, 512 |
| `depth` (4) | `depth` blocks in every stage |
| `global_window_size` (8) | `global_window_size / 2^k` → 8, 4, 2, 1 (must be a multiple of 8) |
| `local_window_size` (4) | the same in every stage |
| `cross_embed_kernel_size` (32), `cross_embed_num_kernels` (unset) | stage 0: powers of two ending at `cross_embed_kernel_size`; stages 1–3: 2, 4 |

The kernel settings follow the original CrossFormer layout: stage 0 is a wide
multi-scale stem and the later stages are two-scale patch merges. Give one
number, `cross_embed_kernel_size`, and the stem runs from 4 up to it (32 gives
4, 8, 16, 32, the WXFormer default; 16 gives 4, 8, 16). Add
`cross_embed_num_kernels` to choose how many stem kernels there are instead
(32 with 2 gives 16, 32; 32 with 5 gives 2, 4, 8, 16, 32). The largest kernel
must be a power of two of at least 4, and the smallest at least 2. Per-stage
lists, `cross_embed_kernel_sizes`, and `cross_embed_strides` are rejected with a
message naming the single-number setting to use.

```yaml
model:
  type: "wxformer_simple"
  dim: 32                       # stage widths 32, 64, 128, 256
  depth: 4                      # blocks per stage
  global_window_size: 8         # 8, 4, 2, 1 across the stages
  local_window_size: 4
  cross_embed_kernel_size: 32   # stem kernels 4, 8, 16, 32; later stages 2, 4
  use_spectral_norm: True       # with these windows: pad to a multiple of 64
  padding:                      # a policy, not pad sizes
    mode: earth                 # earth (default), mirror, or none
    min_pad_lat: 0              # at least this many cells per side
    min_pad_lon: 0
```

With these settings a 181×360 grid is padded to 192×384, and 721×1440 to
768×1472. `credit check` reports the channel counts it expects the model to
measure, and the padding when the grid size is known. Leftover keys such as
`levels`, `channels`, or `image_height` trigger a warning and are otherwise
ignored, but if they disagree with the data the model refuses to build. A full
runnable example is `config/gen_2/examples/wxformer-simple.yml`, and
`credit begin` offers `wxformer_simple` as a model choice.

`wxformer_simple` is a separate model type: it is not meant to load
`wxformer`/`wxformer_base` checkpoints, it has no patch embedding
(`patch_height`/`patch_width` > 1), and it does not run Gen 1 postblocks
(`post_conf`).

---

## CAMulator

**AutoAPI:** {py:obj}`credit.models.camulator.Camulator` &nbsp;·&nbsp; **Config type:** `camulator`

CAMulator is a **climate emulator**: it uses the same CrossFormer encoder–decoder
as WXFormer but is tuned to emulate a climate model (NCAR's CAM) rather than
forecast weather. In practice it is a WXFormer configured for a coarser grid, a
longer time step, and many diagnostic outputs, and it is almost always paired
with the **conservation-fixer postblocks** (mass, water, energy) so the emulated
climate stays physically consistent over long runs.

The config is nearly identical to WXFormer's. The differences you will typically
see are a coarser `image_height`/`image_width`, more `levels`, a large
`output_only_channels` (many diagnostics), and heavier `dim`/`depth`.

```yaml
model:
  type: "camulator"
  frames: 1
  image_height: 192         # coarser CAM grid
  image_width: 288
  levels: 32                # 3D prognostic: U V T Qtot
  channels: 4
  surface_channels: 2       # 2D prognostic: PS, TREFHT
  input_only_channels: 6    # dynamic forcing (4) + static (2)
  output_only_channels: 17  # many climate diagnostics

  dim: [256, 512, 1024, 2048]   # larger than the weather example
  depth: [2, 2, 18, 2]
  global_window_size: [4, 4, 2, 1]
  local_window_size: 3
  cross_embed_kernel_sizes:
    - [4, 8, 16, 32]
    - [2, 4]
    - [2, 4]
    - [2, 4]
  cross_embed_strides: [2, 2, 2, 2]

  use_spectral_norm: True
  interp: True
  padding_conf:
    activate: True
    mode: earth
    pad_lat: [48, 48]
    pad_lon: [48, 48]
```

**Pointers:** the same channel-count and `dim`-pyramid rules as WXFormer apply.
The most important companion setting lives in the **postblocks**, not here — pair
CAMulator with `tracer_fixer`, `global_mass_fixer`, `global_water_fixer`, and
`global_energy_fixer` to conserve physical budgets across long climate rollouts
(see [Postblocks](postblocks_gen2.md)).

To reproduce the released Hugging Face CAMulator checkpoint
([huggingface.co/willychap/camulator](https://huggingface.co/willychap/camulator)) in the gen2 trainer and
`rollout_gen2`, use the [`camulator_gen2`](https://github.com/NCAR/miles-credit/tree/main/climate/camulator_gen2) package in `climate/camulator_gen2/`. It adds the
HF-specific tracer fixer, water penalty, loss and layer freezing as custom objects, and ships
`configs/camulator_hf.yml`; see its README for the HF-to-gen2 mapping and how to compare runs.

---

## Swin Transformer

**AutoAPI:** {py:obj}`credit.models.swin.SwinTransformerV2Cr` &nbsp;·&nbsp; **Config type:** `swin`

A compact **Swin Transformer V2** backbone — the same family of hierarchical
"shifted-window" vision transformer that underpins models like FuXi. Instead of
CrossFormer's cross-scale windows, Swin attends within local windows that shift
between layers so information gradually spreads across the map. It is a good
lightweight alternative backbone and useful for comparison studies.

Note the different parameter names: Swin uses `img_size` (a `[height, width]`
pair), `embed_dim`, `depths`, and `num_heads` in place of WXFormer's
`dim`/`depth`, and `img_window_ratio` to set the window size relative to the
grid. The shared channel-count keys are the same.

```yaml
model:
  type: "swin"
  img_size: [640, 1280]
  patch_size: 4
  embed_dim: 768
  depths: [12]
  num_heads: [8]
  img_window_ratio: 80      # window size = img_size / ratio

  levels: 15
  frames: 1
  channels: 4
  surface_channels: 7
  input_only_channels: 3
  output_only_channels: 0

  drop_path_rate: 0.1       # stochastic depth regularization
  use_spectral_norm: True
  interp: True              # resize output to match the grid
  padding_conf:
    activate: True
    mode: earth
    pad_lat: 80
    pad_lon: 80
```

**Pointers:** `embed_dim`, `depths`, and `num_heads` set capacity;
`img_window_ratio` controls how large each attention window is (smaller ratio →
larger windows → more global context, more memory). Keep `padding_conf` on for
global grids.

---

## U-Net (moved to credit-zoo)

The `unet` (`SegmentationModel`) and `unet_downscaling` (`DownscalingSegmentationModel`) models are built on
`segmentation-models-pytorch`. They now live in [credit-zoo](https://github.com/NCAR/credit-zoo) so core
CREDIT does not depend on that library. The classes and their arguments are unchanged, so existing
checkpoints load as before. Install credit-zoo and register the model through `custom_objects`:

```yaml
custom_objects:
  unet:
    object_type: model
    module_path: credit_zoo.models.unet.unet
    module_name: SegmentationModel

model:
  type: "unet"
  # ... same arguments as before; see config/unet.yml in credit-zoo
```

A config that still says `model.type: unet` without this block fails with the snippet above in the error
message, and `credit check` reports it.

---

## More models: credit-zoo

[credit-zoo](https://github.com/NCAR/credit-zoo) is a companion package of community and reference
architectures that plug into CREDIT, including Aurora, Pangu-Weather, GraphCast, FourCastNet, SFNO, FuXi-ENS,
ClimaX, Stormer, and the U-Net models. They train and roll out through the same `credit` CLI and config
pipeline as the built-in models. See the
[credit-zoo model reference](https://github.com/NCAR/credit-zoo/blob/main/credit_zoo/models/MODELS.md)
for the full list.

credit-zoo is not on PyPI yet. Install it from GitHub alongside CREDIT:

```bash
pip install git+https://github.com/NCAR/credit-zoo.git
```

A zoo model is an ordinary CREDIT model registered from an external package, so you add it with a
[`custom_objects:`](Custom.md) block. The key you choose becomes the `model.type`:

```yaml
custom_objects:
  aurora:                                   # the key you use in model.type
    object_type: model
    module_path: credit_zoo.models.aurora.model   # importable module containing the class
    module_name: CREDITAurora                     # class name

model:
  type: "aurora"
  # ... constructor arguments for the model
```

You don't need to import anything by hand: `load_model` reads `custom_objects` and imports the module.
Each model has a ready-to-run example config in credit-zoo's
[`config/`](https://github.com/NCAR/credit-zoo/tree/main/config) directory with the `custom_objects` block
already filled in. Run `credit check -c your_config.yml` to confirm the class resolves before you train.

---

## Choosing a model

- **WXFormer** — the default choice for weather forecasting; best skill, most
  actively developed.
- **WXFormer-Simple** — the same network, with the data-dependent settings
  measured instead of configured; a good default for new configs.
- **WXFormerColumn** — experimental; try it when global teleconnections or
  vertical coupling matter and you can afford the extra cost.
- **CubedWXFormer** — experimental; WXFormer on a CESM cubed-sphere SE grid,
  for uniform resolution without polar oversampling.
- **CAMulator** — climate emulation with conservation constraints.
- **Swin** — a lighter transformer backbone for comparison or constrained
  hardware.
- **U-Net** (via credit-zoo) — the fastest, simplest baseline; no attention.

Other registered backbones (FuXi, a graph transformer, and downscaling and WRF
variants) are available as `model.type` keys; see the API reference for their
arguments. For published architectures beyond these, check
[credit-zoo](https://github.com/NCAR/credit-zoo) before writing your own.

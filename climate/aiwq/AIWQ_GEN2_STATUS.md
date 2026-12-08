# AIWQ gen2 port — status

Living record for porting the AI Weather Quest (AIWQ) CAMulator ensemble pipeline to CREDIT gen2 and the
released CAMulator (epoch 69). The full approved plan lives in the session plan file; this doc keeps what
we found, what we decided, and where things stand.

Branches:
- `fix/gefs-cam-init` (from `origin/main`): bug fixes that belong in base CREDIT, one commit each. Local only.
- `aiwq-gen2` (from `origin/camulator-fixes`, with `fix/gefs-cam-init` merged): this package. Unmerged by design.

## Decisions (2026-11-24)

- The new pipeline is research only. The live pipeline stays untouched.
- Validate on one or two inits with full 341-member runs; the old code is not rerun.
- Score against the official AIWQ weekly obs. The user downloads them, because it needs the team credential.
- CO2 uses the actual value (433 ppm in 2026, +4.4σ above the training years).
- Extra daily 2-D fields are saved.
- `aiwq-gen2` may be pushed as an unmerged branch.
- Open:
  - ~~A.~~ SST/ICEFRAC time evolution: decided 2026-11-24 to hold the GEFS init snapshot, as the live pipeline does, with the value conventions fixed.
  - ~~E.~~ Qtot species: decided 2026-11-24 to match training, i.e. sphum + rainwat + snowwat + graupel, then clip per level to the training maximum.

## Do not touch (the live weekly job depends on these)

- `/glade/work/cbecker/miles-credit/`: the live env imports `credit` editable from here (a non-git copy).
- `/glade/work/cbecker/conda-envs/miles-credit`
- `/glade/derecho/scratch/cbecker/pert_file_tmp.nc` (written every week by `make_ensemble_aiwq.py`)
- `/glade/work/cbecker/AIWQ_models/` (read only)
- Everything under `/glade/work/kjmayer/` and `/glade/derecho/scratch/kjmayer/` (read only)

## The old pipeline

Driver: `/glade/work/kjmayer/research/AIWQ_subCESMulator/miles-credit/scripts/submit_aiwq.sh`. That checkout is NCAR/miles-credit branch `aiwq-c` with local edits. It runs on Casper with 1 GPU and a 24 h walltime, at the Thursday 00Z init.

1. `gefs_init.py` → `credit/gefs.py`. Downloads GEFS c00 + p01–p30, ~114 GB per date. Regrids to f09 with `/glade/work/dgagne/camulator_gefs_weights.nc`. Interpolates to CAM hybrid levels. Sets Qtot = the sum of 6 species.
2. `prepare_init.py`. Builds the forcing from the CESM run year file, but holds SST (= GEFS `tsea`) and ICEFRAC at the init value for all 32 days.
3. `make_ensemble_aiwq.py`. Each GEFS member gets 1 copy plus 10 members at ±0.15 × 5 random RP files, giving 341 in total.
4. `realtime_wrapper.py` + gen1 `rollout_realtime.py`. Runs the 341 members one after another at batch 1. Each takes ~106 s and reloads the checkpoint; the whole rollout takes ~6–10 h.
5. `prepare_forecast.py`. Computes weekly mean/sum and quintile probabilities against the 20-yr CESM thresholds, then regrids to 1.5°.
6. `submit_forecast.py`. Submits as `NSFNCAR / subCESMulator`.

Model: epoch 88 of `wxformermod_sharp_SpatPS_pxshf` (trained 1980–2012, z-score normalization, 15 diagnostics, net-flux energy fixer). The live copy is `/glade/work/cbecker/AIWQ_models/checkpoint.pt`. It is identical to `/glade/campaign/cisl/aiml/wchapman/CAMulator_save/wxformermod_sharp_SpatPS_pxshf/checkpoint.pt00088.pt` and has a `model.yml` next to it.

## Problems found (read-only checks, 2026-11-19 init unless noted)

| # | Problem | Evidence | Where it gets fixed |
|---|---|---|---|
| 1 | U/V 1.5× too strong | `unstagger_winds` computed `0.5*a + b`. Raw GEFS max \|u\| is 107 m/s; the IC has 154 m/s. | base CREDIT (`fix/gefs-cam-init`) |
| 2 | SST outside the training conventions | Training floors SST at exactly 273.0 K (ice and cold water) and fills land with 283.0. The live forcing has 9,489 points below 273 K, down to 236 K (GEFS skin temperature over ice), frozen for 32 days. | aiwq forcing step |
| 3 | Qtot defined differently from training, with tropopause outliers | Training Qtot = Q + RAINQM + SNOWQM exactly (no cloud liquid or ice). Near the tropopause (88–168 hPa), GEFS vapour alone reaches z = 280–917 against training maxima of 38–88. GEFS snow + graupel there is 0.3–1.6 g/kg, against at most 0.04 g/kg in CAM. Perturbed members can go negative. | aiwq IC step (decision E plus a per-level clip) |
| 4 | PS not on CAM terrain | GEFS and CAM terrain differ by 141 m RMS over land (up to 1,157 m). corr(PS anomaly, Δz) = −0.89. PS z-score RMS is 3.5–6 over terrain and falls to 0.6–0.98 after a hypsometric adjustment. | base CREDIT (opt-in `--target_phis`) |
| 5 | Weekly pr sum windows | Week 3 sums 31 six-hour steps and week 4 sums 29, instead of 28. | aiwq products step |
| 6 | Silent failures | Save errors are swallowed, a NaN triggers a silent `break`, and file counts are never checked. | aiwq driver |
| 7 | Threshold file ends 2026-12-31 | Live post-processing raises a KeyError from the 2026-12-10 init onward. | outside this work (user's call) |

Checked and fine: forcing time alignment, fixer formulas and signs for this data, the tracer fixer, normalization alignment, and PRECT units. PRECT is in m per 6 h; its `m s**-1` label is wrong.

## Base CREDIT fixes (`fix/gefs-cam-init`)

| Commit | Fix |
|---|---|
| ab73a2f2 | `unstagger_winds`: average both edges (bug 1) |
| 5ebc9ad7 | `load_member_tiles`: the `else: raise` hung off `if "smc"`, so any request without smc raised |
| ed32f4fb | `download_gefs_run`: `fs.get`/`fs.du` used the bare file name instead of the GCS path |
| 9b5818ae | `regrid_member`: the `levp` loop used the `lev` size, so the surface `zh` interface stayed 0 |
| b5f4c279 | Opt-in hypsometric PS adjustment to the target terrain, with lapse-rate T below the GEFS surface (`--target_phis`) |

Tests: `tests/test_gefs_cam_init.py` (14 tests). Each fix's test fails without it.

Found on `main` but not used by this pipeline (commit if wanted):
- `transforms_global.py:385` takes the whole tensor when `num_forcing == 0`.
- `output.py` `str.strip(suffix)` strips characters, not a suffix.
- `output.py` swallows every exception.
- `credit rollout --ensemble-size` is parsed and then dropped.
- `interp.py` applies one `P0` to both hyam and hyai.

## Data and paths

| What | Path |
|---|---|
| Raw GEFS tiles (live job) | `/glade/derecho/scratch/kjmayer/CREDIT_runs/AIWQ_init/GEFS/gefs.YYYYMMDD/00/{c00,p01..p30}/` (dates from 2026-05-07; scratch purge active) |
| Old parent ICs | `.../AIWQ_init/GEFS_CAM/gefs.YYYYMMDD/00/gefs_cam_grid_{member}.nc` |
| Old perturbed ICs | `.../AIWQ_init/CREDIT_runs_realtime/AIWQ_inits/YYYYMMDD/GEFS_ICs.NNN.i.YYYY-MM-DD-00000.nc` |
| Old forcing | `/glade/derecho/scratch/kjmayer/CREDIT_runs/S2Socnlndatm_MLdata/AIWQ_inits/b.e21.CREDIT_climate_branch_allvars_GEFSicefracandsst_YYYY-MM-DD.zarr` |
| CESM forcing source | `/glade/derecho/scratch/kjmayer/CREDIT_runs/S2Socnlndatm_MLdata/b.e21.CREDIT_climate_branch_allvars_YYYY.zarr` |
| Old raw output | `.../CREDIT_runs_realtime/AIWQ_rollout/camulator/YYYY-MM-DD/YYYY-MM-DDT00Z/pred_NNN_*_FFF.nc` (05-28 … 11-19) |
| Old submissions | `.../CREDIT_runs_realtime/submitted_forecasts/` |
| Quintile thresholds | `/glade/work/jaye/aiwq/aiwq.20yr.quintiles.weekly.nc` (CESM 20-yr; mm/week, K, Pa) |
| RP perturbation files | `/glade/campaign/cesm/development/cross-wg/S2S/CESM2/CAMI/RP/MM/CESM2.cam.i.MMM.diff.N.nc` |
| CAM statics (PHIS, hyai in Pa) | `/glade/derecho/scratch/kjmayer/CREDIT_runs/S2Socnlndatm_MLdata/b.e21.CREDIT_climate.statics_1.0deg_32levs_latlon_F32_hyai_fixed.nc` |
| Epoch 69 | `/glade/derecho/scratch/wchapman/CREDIT_runs/NEW_CLI_JOHN_CASPER_extended_v2/checkpoint.pt00069.pt`, scaler `/glade/campaign/cisl/aiml/credit/cesm_exercise/scaler_spatial_PS.json` |
| Epoch-69 training data | `/glade/campaign/cisl/aiml/credit/cesm_exercise/data/b.e21.CREDIT_climate_branch_1980_YYYY_zmdata_ERA5scaled_zmdata_Qtot.zarr` |
| Epoch-88 mean/std | `/glade/campaign/cisl/aiml/wchapman/MLWPS/STAGING/{mean,std}_6h_1980_Coupled_2000_2012_32lev_1.0deg_ERA5scaled_F32_Qtot_Mixed_Modal.nc` |

## Casper setup

- Clone: `/glade/work/cbecker/miles-credit-aiwq`, on branch `aiwq-gen2`. Updates arrive as thin git bundles in `/glade/derecho/scratch/cbecker/aiwq_gen2/bundles/` (`git pull --ff-only <bundle> aiwq-gen2`).
- Env: `/glade/work/cbecker/conda-envs/credit-aiwq` (7.8 GB). Built in this order:
  1. conda-forge `python=3.12 esmpy xesmf`
  2. `torch==2.11.*` from the cu126 index
  3. `pip install -e .`, then `-e climate/camulator_gen2 --no-deps` and `-e climate/aiwq --no-deps`, then pytest
  4. `torchvision==0.26.0+cu126` from the cu126 index (`--no-deps --force-reinstall`)
- Step 4 is needed because `-e .` pulls torchvision 0.26.0 from PyPI, and that build fails with `operator torchvision::nms does not exist`.
- pip reports missing optional dependencies for marimo, fastapi and herbie-data. This pipeline uses none of them.
- Put the conda and pip caches under `/glade/derecho/scratch/cbecker/aiwq_gen2/`, because `/glade/work/cbecker` is 92% full.
- One-command run (2026-12-08): `climate/aiwq/pbs/run_forecast.sh INIT [ep69|ep88]` checks the inputs and submits `build_ics.pbs` (ICs, then the forcing) → `ensemble.pbs` → `products.pbs` chained with `afterok`. The three job scripts take their paths from `pbs/paths.sh` (defaults: the setup above, outputs in `/glade/derecho/scratch/$USER/aiwq_gen2`), so a colleague can run it with their own output dir, project and env. Usage is in the package README.
- Weekly cron (2026-12-08): `climate/aiwq/pbs/cron_forecast.sh`, for NCAR's cron server (`crontab` is not allowed on Casper login nodes). Hourly on Thursdays and Fridays it waits for the live job's GEFS download (403 files, quiet for 30 min, size stable), then runs `run_forecast.sh` with `QUEUE=casper@casper-pbs` and `WEEKS=auto`, once per init (markers in `$W/cron/`). Tested on Casper in a bare environment with dry runs (waiting, complete, marker, lock, failure); the input checks need 128 MB without `conda activate`, inside the cron server's 1 GB limit. Not yet installed in a crontab.
- Sending to AIWQ (2026-12-08): `aiwq/submit.py` + `pbs/submit.pbs`, a cleaned-up `submit_forecast.py` (all six files checked before any upload, latitude ordered by value, the package's dead first-edition FTP step skipped, each upload confirmed, a `SUBMITTED_*` receipt). Submits as `NSFNCAR` / `subCESMulator`: gen2 replaces the live model. The token is set by hand in the glade checkout (`TOKEN` in `aiwq/submit.py`), never committed. `run_forecast.sh` queues it as a fourth job only with `SUBMIT=1`; `cron_forecast.sh` sets `SUBMIT=1` by default. Runs in the live job's env (`SUBMIT_ENV`), because ECMWF's `sites-toolkit` is not on PyPI. Tested with a stand-in package and stand-in `qsub`; nothing has been sent.
- Own GEFS download (2026-12-08): `aiwq/gefs_download.py` + `pbs/download_gefs.pbs` fetch an init's 403 cold-start files (121.8 GB) from NOAA's public bucket `gs://gfs-ensemble-forecast-system/gefs.YYYYMMDD/00/atmos/init/{member}/` into `$W/gefs` (the new `GEFS_ROOT` default), resuming by file size, writing `.part` files and renaming them. The 2026-12-03 files were posted 03:31-03:55 UTC; the bucket still has 2025-12-04. `run_forecast.sh` queues the download first when `GEFS_ROOT` lacks the init (refusing if the bucket is incomplete); `cron_forecast.sh` now waits for the bucket instead of the live job's download. So gen2 no longer needs the live job. Download speed on Casper not yet measured.
- Fixed the same day: `cron_forecast.sh` set `WEEKS=auto` after `paths.sh` had already defaulted it to "3 4", so the 2026-12-10 cron run would have stopped at "no thresholds for week 4" instead of making week 3.

## Progress

- [x] Audit and plan (2026-11-24)
- [x] Base fixes, 5 commits on `fix/gefs-cam-init`
- [x] `aiwq-gen2` worktree and package scaffold
- [x] Casper clone and `credit-aiwq` env
- [x] Gate: both checkpoints load strictly into gen2 `camulator` (`python -m aiwq.check_checkpoint`), 2074 tensors each:
  - epoch 88: 875,503,404 values
  - epoch 69: 875,545,562 values (2 more diagnostic output channels)
- [x] Port check (2026-11-24): gen2 + epoch 88 from the live pipeline's own 2026-10-22 member-001 inputs reproduces its saved output (see below)
- [x] ICs for 2026-10-22 (`aiwq.ics`, `pbs/build_ics.pbs`; see below)
- [x] Forcing for 2026-10-22 (`aiwq.forcing`; see below)
- [x] Batched driver (`aiwq.rollout`), gate and profile (see below)
- [x] Ensemble job array (`pbs/ensemble.pbs`); 2026-10-22 epoch-88 and epoch-69 FP32 ensembles submitted on V100s
- [x] Products (`aiwq.products`; see below)
- [x] Scoring code (`aiwq.score`) and obs download script (`scripts/fetch_aiwq_obs.py`); see below
- [x] Both 2026-10-22 FP32 ensembles complete: 341 members each, epoch 88 and epoch 69, V100 job arrays.
- [x] Products built for both ensembles.
- [x] Official obs downloaded through ecbox with the team's Branca token. Week 4 obs (16–22 Nov) were not yet published on 2026-11-24.
- [x] Week-3 scores (see below).
- [ ] Week 4 once its obs are published; perturbation study; more inits.
- [ ] Evaluation on 2026-10-22: old vs gen2 + epoch 88 vs gen2 + epoch 69; perturbation study

## Port check result (phase 2, 2026-11-24)

What was run:
- `configs/aiwq_ep88.yml` through stock `rollout_gen2.py`.
- Inputs: the live pipeline's own IC (`GEFS_ICs.001.i.2026-10-22-00000.nc`) and forcing zarr.
- Comparison: `python -m aiwq.portcheck` against the live `pred_001_*` files. MSLP is recomputed with the live `interp.py`. Numbers are area-weighted relative RMS (difference RMS / spatial std of the old field).

| Run | Lead | TREFHT | PRECT | MSLP |
|---|---|---|---|---|
| Local CPU, fp32 (8 steps, 45 min) | 6 h – 2 d | ≤ 7e-6 | ≤ 5e-5 | ≤ 2e-5 |
| Casper L40 (`pbs/portcheck_ep88.pbs`; 128 steps in 3 min 20 s including model load) | 6 h – 2 d | ≤ 3e-6 | ≤ 3e-5 | ≤ 2e-5 |
| | 7 d | 5e-6 | 6e-5 | 2e-5 |
| | 14 d | 7e-5 | 8e-4 | 2e-4 |
| | 21 d | 6e-4 | 8e-3 | 2e-3 |
| | 32 d | 3e-2 | 0.17 | 6e-2 |

**Conclusion:** the gen2 port reproduces the live pipeline to float32 rounding. The old outputs are float32: TREFHT differs by ≤ 4e-4 K and MSLP by ≤ 0.07 Pa in the first 2 days.

**What the later growth means:** differences grow only by chaotic amplification of round-off. The old run used an unknown GPU, while this run used an L40 with cuDNN TF32 on and matmul TF32 off. Round-off stays below 1e-4 for about 2 weeks and reaches the percent level only by day 32. Tiny perturbations therefore grow slowly in this model. That matters for the perturbation study: the GEFS-vs-RP spread comparison is planned under phase 8.

Practical notes:
- `rollout_gen2.py` picks CUDA, then MPS, then CPU, and has no device flag. Local checks patch `credit.distributed.select_device` to force CPU, because CAMulator convolutions have been wrong on MPS. This is also slow locally (5.6 min/step on CPU).
- Casper L40 jobs go to the `vis` queue, and `gpu_type` must sit inside the `select` chunk.

## New initial conditions (phase 3, 2026-11-24)

How they were built:
- `python -m aiwq.ics`, run by `pbs/build_ics.pbs` with `-v INIT=2026-10-22`. All 31 members took 1 min 40 s with 8 workers on one Casper CPU node.
  - The job used 134 GB of its 160 GB request, about 16 GB per worker. Raise `mem` before adding workers.
- Output: `/glade/derecho/scratch/cbecker/aiwq_gen2/ics/gefs.20261022/00/gefs_cam_{member}.nc`, 633 MB in total.
- Each file holds U, V, T, Qtot (32 levels), PS and TREFHT, plus TS (`tsea`), `tref`, ICEFRAC and LANDFRAC for the forcing step.
- Qtot is clipped to `[0, max]` per level. The maxima come from `aiwq.training_ranges`: every 29th step of the 1980–2014 training zarrs, 1,785 samples, written to `.../training_ranges/training_range_qtot.nc`.

`python -m aiwq.ic_checks` against the live ICs (`ic_checks.csv` next to the files). Values are min / median / max over the 31 members.

| Check | New | Live (2026-11-19 c00, for reference) |
|---|---|---|
| U, V RMS ratio new/live | 0.667 / 0.667 / 0.667 | (1.5× too strong) |
| max \|U\| (m/s) | 90.0 / 90.8 / 92.0 | 134.9 / 136.3 / 138.0 on 10-22 |
| PS z RMS, 0–200 m | 1.07 / 1.09 / 1.11 | 1.15 |
| PS z RMS, 200–1000 m | 0.79 / 0.80 / 0.82 | 3.5 |
| PS z RMS, 1000–2000 m | 0.72 / 0.73 / 0.74 | 6.0 |
| PS z RMS, >2000 m | 0.46 / 0.48 / 0.48 | 3.8 |
| Qtot max z | 161 / 161 / 195 (training max ≈ 375) | up to 917 from vapour alone |
| Qtot above training max / negative | 0 / 0 | — |
| T max \|z\| | 2.90 / 2.97 / 3.06 | — |

**How much the clip touched:**
- 78,318 values across the 31 members, 0.14% of all Qtot values.
- Most of it is in the stratosphere (0.3–0.5% at 25–75 hPa, where GEFS is moister than any CESM sample) and the mid-troposphere (0.25–0.37% at 320–610 hPa, convective cores where GFS snow and graupel exceed CAM's).
- Clipping removes water, so the mass and water fixers see slightly drier columns there.

## Forcing (phase 4, 2026-11-24)

What the live forcing does (`prepare_init.py`):
- It keeps CESM's 283 K land fill, which is correct.
- It holds the GEFS day-0 skin temperature on every ocean point and GEFS ice everywhere for all 32 days. On 2026-10-22 ICEFRAC never changes, and SST changes at only one point, where CESM's land fill flips.
- Pulling SST from the CESM run file would not help. That file is one free-running year: against a 1995–2014 CESM climatology, its 2026-10-22 anomaly correlates −0.20 with the real one, Niño 3.4 is −1.6 K against +3.5 K observed, and its RMS distance from the real ocean (2.27 K) is larger than climatology's (1.90 K).
- **Decision:** keep persistence and fix the values.

Errors in the live 2026-10-22 forcing:
- 9,278 ocean points below 273 K (down to 235.5 K): ice-surface temperature.
- 51 coast points above the training maximum of 305.3 K (up to 324.7 K): land skin temperature.
- 203 land points with ice (up to 0.87).

Training conventions, checked on 1990/2000/2010 samples:
- The land fill is 283.0 K on 17,283 always-land points. The CESM 2026 init mask is the same plus one point.
- With ice above 0.01, ocean SST is exactly 273.0 K at 87–99% of points (99.5% on 22 October). The rest is warmer marginal-ice water.
- SST never goes below 273 K. ICEFRAC on land is at most 0.01.

`python -m aiwq.forcing` (6 s on the Casper login node) writes `/glade/derecho/scratch/cbecker/aiwq_gen2/forcing/cam_forcing_20261022.nc`, 129 six-hourly times, using:
- SOLIN and co2vmr_3d from the CESM 2026 run file, matched by month/day/hour. These equal the live file to float32 rounding (SOLIN 6e-5).
- SST from GEFS c00 `tref` on pure-water cells:
  - `tref` equals `tsea` within 0.6 K and is no cleaner under ice or on coasts.
  - Floored at 273 K; land 283 K.
  - Ice-free coast cells where GEFS's regridded land fraction is above 0.05 are filled from neighbouring water, with ice counted as 273 K.
- ICEFRAC = GEFS c00 `fice` clipped to [0, 1], and 0 on land.

Changes against the live file:

| | Points | new − live |
|---|---|---|
| Pure open water | 27,516 | mean +0.16 K (`tref` − `tsea` +0.13 K; plus 1,086 sub-freezing cells raised to 273 K) |
| Under ice (live < 273 K) | 9,278 | mean +9.2 K, max 37 K |
| Filled coast cells, GEFS land 5–20% | 614 | mean \|Δ\| 0.7 K vs own `tref` |
| Filled coast cells, GEFS land 20–50% | 767 | mean \|Δ\| 1.7 K |
| Filled coast cells, GEFS land > 50% | 1,276 | mean \|Δ\| 4.3 K, max 23 K |
| ICEFRAC on land | 203 | max 0.87 → 0 |

After the fix, 5 ocean points are above 305.3 K (max 305.43 K, warm pool).

The coast threshold (`coast_tol=0.05`) is conservative. At 0.2, 614 more cells would keep their own GEFS value (about 0.7 K difference).

Data availability:
- Kirsten's scratch has CESM run years 2000–2002, 2025, 2026 and 2027; 2003–2021 have been purged.
- The 2027 file appeared on 2026-12-03 (47 variables, all of 2027 at 6 h). Before that no 2027 file existed, so this note used to say that inits from 2026-12-03 would fail. They don't: the live 2026-12-03 init ran with it and submitted on 2026-12-04.
- `aiwq.forcing` falls back to the latest earlier year (added 2026-11-24, 3bd83691):
  - Only SOLIN, co2vmr_3d and the land mask come from this file.
  - SOLIN changes by ~0.03% a year (2025 vs 2026 on 31 Dec: max 0.41 W/m²).
  - CO₂ is spatially uniform and rises 2.99 ppm/yr through 2026.
  - So the latest year is reused with dates relabelled, and CO₂ is raised by that year's own increase. The substitution is recorded in the file attribute `cesm_year_substitutions`.
  - Checked on Casper: the 2026-10-22 forcing rebuilt identically, and a 31 Dec → 1 Jan 2027 window gives continuous CO₂ (433.507 → 433.522 ppm).
- NaN in selected values now raises. The live 2025 file is NaN except near 31 Dec.
- With the 2027 file in place, the fallback is no longer needed for 2027 starts; it stays for later years.
- The thresholds file (`aiwq.20yr.quintiles.weekly.nc`) still ends on 2026-12-31 (checked 2026-12-08). Week 4 of the 2026-12-10 start (4–10 Jan 2027) has no thresholds in it. Gen2 handles this since 2026-12-08: `aiwq.products.threshold_date` uses the same calendar day of the nearest year in the file (2027-01-04 → 2026-01-04; 29 Feb → 28 Feb). The file's 2025 and 2026 values for the same day differ by a median of about 4% of the q20–q80 width (tas 0.04–0.09 K, pr 0.1–0.3 mm/week, mslp 7–28 Pa; 95th percentile 0.4–0.7 K, 2.2–3.6 mm, 131–164 Pa). Proper 2027 thresholds need CESM run years 2007–2026: on kjmayer's scratch 2003–2021 are empty, 2022–2024 absent, and 2026 holds forcing fields only. `WEEKS=auto` is gone; every run makes weeks 3 and 4.

## Ensemble driver (phase 5, 2026-11-24)

Pieces:
- `aiwq.perturb`: the live 31 × 11 RP ensemble, using the live member numbering and ±0.15 pairs. File numbers are seeded by (init, GEFS member). FV winds are unstaggered by averaging, and Qtot is re-clipped. RP files are on the CAM grid, with latitude south to north and the same 32 levels.
- `aiwq.rollout`: members ride on the batch dimension through stock `run_forecast`, and the model is loaded once per process. Members are split by torchrun rank or PBS array index, with one zarr part per rank.
- `aiwq.outputs`:
  - On-device 6-hourly TREFHT, PRECT, PS and T_bottom.
  - Daily means of all 2-D outputs plus Z500, U200, U850 and T850.
  - Raises on any non-finite value and on a missing step.
- **Z is computed from interface geopotential.** The stock gen2 `credit/postblock/geopotential.py` (level centres, sign-flipped) puts Z500 +33 m high against CESM's own Z500 (2010 samples). The interface method is within −2.3 m mean, 3 m RMS. This is a base-CREDIT issue to raise separately: changing it affects ERA5 models.

Gate (`pbs/gate_driver.pbs`, L40, TF32 off): members 1, 2, 3 and 12 as one batch, against batch-1 stock `rollout_gen2` runs of the same saved ICs, over 8 steps:

| Variable | Relative RMS | Max \|Δ\| |
|---|---|---|
| PS | ≤ 6e-6 | 0.06 Pa |
| TREFHT | ≤ 6e-6 | 4e-4 K |
| T_bottom | ≤ 9e-6 | 4e-4 K |
| PRECT | ≤ 3e-5 | — |

No growth with lead time.

**Bug the gate caught:** the dataset picks forcing by the timestamp in its key `(init + step·dt, step)`. The first driver version passed `(init, step)`, which froze the forcing at its init value after step 1 (up to 65% PRECT difference by step 8). Fixed in 36fc60c5.

Profile (L40, s/step):

| | Model | Everything else | Per member-step |
|---|---|---|---|
| batch 1, TF32 off | 0.24 | 0.05 | 0.27–0.30 |
| batch 8, TF32 off | 1.87 | 0.09 | 0.245 |
| batch 8, TF32 on | 1.13 | 0.08 | 0.152 |

- The model is compute-bound already at batch 1. Batching only saves fixed per-step overhead (scaler, inverse scale, wind filter, output).
- Peak GPU memory is 9.4–10 GiB at batch 8.
- A first run on the same L40 was ~4× slower and uneven (0.7–2.8 s per member-step), probably because the node was shared. Expect variable timings on `vis`.

Full ensemble (341 × 128 = 43,648 member-steps) at these rates:

| | 1 L40 | 4 L40s (array) |
|---|---|---|
| TF32 off | ~3.0 h | ~45 min |
| TF32 on | ~1.8 h | ~28 min |

Live pipeline for comparison: ~6–10 h.

## Products (phase 6, 2026-11-24)

How the 20-year CESM thresholds were made (`/glade/work/jaye/aiwq/5_category_edges_weekly.ipynb`; the AIWQ package's `complete_20yr_quintiles`):
- **Day D** = valid times D 06Z .. D+1 00Z (`resample(time="D", closed="right")`).
- **Week** = the 7 days from its Monday (`rolling(7).shift(-6)`, labelled by the Monday).
- **tas** = daily-mean TREFHT.
- **pr** = daily sum of PRECT, in mm.
- **mslp** = CAM `cpslec` on daily-mean PS and daily-mean level-31 T. The pressure is taken at the level nearest 150 m above ground, which is level 30 at every point on 2010 CESM daily means. Against CESM's own PSL this is −9 Pa mean, 42 Pa RMS.
- The thresholds came from the CESM run years in `S2Socnlndatm_MLdata`. Those are now mostly purged, and the 2026 file has only forcing fields (its state variables are NaN).

`aiwq.products build --ensemble ...` follows those definitions exactly:
- weekly TREFHT mean;
- PRECT × 4 × 1000 summed over the 7 daily means;
- MSLP from `PS_daily` and `T_bottom_daily` with `mslp_cam` (matches the thresholds' function to 4e-4 Pa);
- then quintile probabilities and the live xESMF bilinear 1.5° regrid.

The live products differed from the thresholds:
- pr summed 31 steps (week 3) and 29 steps (week 4);
- tas and mslp windows ran 6 h early (Monday 00Z .. Sunday 18Z);
- mslp was a 6-hourly ECMWF-style reduction averaged, not CAM's formula on daily means.

Gate (`pbs/products_gate.pbs`): `--live-dir` rebuilds the 2026-10-22 products from the 43,648 live per-step files with the live windows. All 6 files are identical to the submitted ones (max |Δ| 0.0, 0 of 145,200 points), in 4 minutes on 16 cores. The 6 products tests also pass on Casper, including the regrid test, which needs xESMF.

## Scoring (phase 7 setup, 2026-11-24)

Competition scoring, from AI_WQ_package 3.29 `forecast_evaluation`:
- `conditional_obs_probs(obs, obs_quintile_bounds)` turns each week's observation into its observed category, using the observed 20-year quintile climatology.
- `work_out_RPSS(fc_probs, obs_probs, variable, land_sea_mask)` gives RPSS against climatological 0.2 probabilities.
- tas and pr are scored over land only (mask ≥ 0.5); mslp everywhere. Global means are latitude-weighted with normalized cos(lat).
- Forecasts are categorized with the CESM model climatology; observations with the observed climatology.

`scripts/fetch_aiwq_obs.py` is the user's step:
- It downloads, for each forecast week's Monday, the weekly obs and the observed quintile climatology for tas, pr and mslp, plus the land–sea mask, using the package's own functions.
- It prompts for the team credential and never stores it.
- It must run in an env with ECMWF's `sites-toolkit` (internal git, not on PyPI). Kirsten's `AIWQ2025` env has it:

  ```
  module load conda; conda activate /glade/work/kjmayer/conda-envs/AIWQ2025
  python /glade/work/cbecker/miles-credit-aiwq/climate/aiwq/scripts/fetch_aiwq_obs.py --init 2026-10-22 --out-dir /glade/derecho/scratch/cbecker/aiwq_gen2/obs/20261022
  ```

  For 2026-10-22 the weeks start 26 Oct, 2 Nov, 9 Nov and 16 Nov.
- Beware: a PyPI package named `sites` exists and is unrelated. Do not install it.

`aiwq.score` (credit-aiwq env, which now has `ai_wq_package` 3.29 `--no-deps` and dask):
- reads those files as the package's download functions do;
- puts each product file on the obs grid (products run south→north, obs north→south);
- tabulates RPSS per arm × variable × week.
- Tests cover a perfect forecast (1), a climatological forecast (0) and grid orientation.

## Obs download notes (2026-11-24)

- `ftp.ecmwf.int:21` is unreachable from every network tried: the Casper login node, an HTC node, a V100 node, and the user's Mac.
- ecbox (`sites.ecmwf.int:443`) is reachable from all of them. It needs the team's **Branca token**: a 142-character token, different from the credential in the live scripts, which ecbox rejects with "Not a Branca token".
- `fetch_aiwq_obs.py` therefore skips FTP by default, resumes, and copies Kirsten's local land–sea mask (the same competition file).
- Files are in `/glade/derecho/scratch/cbecker/aiwq_gen2/obs/20261022/`.

## First scores: 2026-10-22 init, week 3 (9–15 Nov)

RPSS (`aiwq.score`, competition functions; tas and pr over land):

| | live (as submitted) | gen2 + ep88 | gen2 + ep69 |
|---|---|---|---|
| mslp | −0.124 | −0.349 | **+0.127** |
| pr | −0.233 | −0.224 | −0.342 |
| tas | −0.315 | −0.420 | −0.328 |

Area-weighted mean quintile probability (bins 1→5) against the observed category frequency, week 3:

| | observed | live | ep88 | ep69 |
|---|---|---|---|---|
| tas | .11 .15 .18 .21 .35 | .20 .15 .17 .20 .28 | .24 .14 .16 .19 .27 | .22 .14 .16 .19 .30 |
| pr | .17 .18 .20 .22 .23 | .28 .16 .17 .18 .21 | .26 .16 .17 .18 .23 | .35 .15 .15 .16 .19 |
| mslp | .16 .15 .13 .12 .44 | .26 .17 .16 .16 .25 | .31 .18 .15 .15 .22 | .17 .17 .16 .18 .32 |

The mean of the largest quintile probability is 0.41–0.52 in every arm.

Reading:
- One week of one init is very noisy, and there is no consistent improvement yet.
- All arms are overconfident: about half the probability lands on one quintile at week 3, so RPSS is negative almost everywhere. This is consistent with the slow small-perturbation growth seen in the port check.
- Each arm is also shifted relative to the CESM climatology:
  - ep69 is too dry (35% in the lowest pr quintile against 17% observed), but gets the high-pressure week's MSLP best.
  - ep88 puts too much weight on low MSLP.
- Next: week 4 and more inits. The spread study below rules out "members do not diverge" as the cause of the overconfidence.

## Spread study: GEFS vs RP perturbations (epoch 69, 2026-10-22)

`aiwq.spread` (`pbs/spread.pbs`, ~1 min on 8 cores). Spread = sqrt of the area-weighted global mean ensemble variance of daily means. Chart: `figs/spread_ep69_20261022.png`; CSVs in `$W/spread/20261022/ep69_fp32/`.

Initial spread (global RMS):

| | GEFS, 31 parents | RP around c00, 11 |
|---|---|---|
| U column mean (m/s) | 0.99 | 1.81 |
| T column mean (K) | 0.34 | 0.70 |
| Qtot column mean (g/kg) | 0.13 | 0.13 |
| PS (hPa) | 0.33 | 1.58 |

Spread vs lead day (selected):

| | day 1 | day 7 | day 14 | day 21 | day 28 |
|---|---|---|---|---|---|
| Z500 (m), GEFS 11 unperturbed | 2.9 | 18.8 | 48.8 | 66.5 | 68.3 |
| Z500 (m), RP around c00 | 17.9 | 43.7 | 62.8 | 67.0 | 71.5 |
| Z500 (m), all 341 | 16.7 | 44.2 | 61.3 | 67.2 | 70.9 |
| T850 (K), GEFS 11 unperturbed | 0.20 | 0.96 | 2.23 | 2.82 | 2.95 |
| T850 (K), RP around c00 | 0.67 | 2.01 | 2.66 | 2.91 | 2.95 |
| Precip (mm/day), GEFS 11 unperturbed | 1.15 | 2.98 | 4.76 | 5.11 | 5.13 |
| Precip (mm/day), RP around c00 | 1.65 | 4.13 | 5.12 | 5.04 | 4.96 |

Reading:
- The ±0.15 RP perturbations are about 2× the GEFS initial spread in winds and temperature and 5× in PS. Day-1 Z500 spread is about 6× larger.
- Spread grows quickly in both. By about day 20, every member set reaches the same level (Z500 ~70 m, T850 ~3 K, 2-m T ~1.9 K, precip ~5 mm/day) and stays there through week 4.
- In weeks 3–4, 11 GEFS members, 11 RP copies of one GEFS member and all 341 members have the same spread. The perturbation type does not matter for weeks 3–4 spread.
- So the week-3 overconfidence is not because the members fail to diverge. More likely, the model's saturated spread for weekly means is narrower than the CESM climatology behind the thresholds, or the ensemble as a whole is shifted (see the bias in the quintile table above). This corrects the earlier guess that slow growth was the cause.
- Still untested: comparing the saturated spread of weekly means with the spread in the 20-yr CESM threshold climatology.

## Calibration check: blending with climatology (2026-10-22, week 3)

`aiwq.calibrate` replaces each product with α·p + (1 − α)·0.2 and rescores it (~4.5 min on the login node; CSV `$W/products/20261022/calibration_week3.csv`). At α = 1 it reproduces the RPSS table above. The best α is fitted on the week it scores, so it is an in-sample upper bound.

| RPSS | live α=1 | best α | ep88 α=1 | best α | ep69 α=1 | best α |
|---|---|---|---|---|---|---|
| mslp | −0.124 | +0.030 (0.3) | −0.349 | 0 (0) | +0.127 | **+0.160 (0.7)** |
| pr | −0.233 | 0 (0) | −0.224 | 0 (0) | −0.342 | 0 (0) |
| tas | −0.315 | +0.001 (0.1) | −0.420 | 0 (0) | −0.328 | +0.007 (0.1) |

Reading:
- For pr and tas, shrinking toward climatology never gets above zero for any arm: RPSS falls steadily as α rises from 0. With these probabilities, this week has no usable signal for pr or tas. The problem is where the probability sits, not only how sharp it is.
- For mslp, epoch 69 has a real signal. Shrinking it by 30% raises RPSS from +0.127 to +0.160. The live forecast only gets to +0.03, and epoch 88 has none.
- One week of one init; an α worth using would have to be fitted on many inits.

## Week 4 scores (2026-10-22 init, 16–22 Nov; obs fetched 2026-11-28)

RPSS (`aiwq.score --weeks 3 4`, CSV `$W/products/20261022/rpss_weeks34.csv`); best blend with climatology in brackets (`aiwq.calibrate --week 4`, in-sample):

| | live (as submitted) | gen2 + ep88 | gen2 + ep69 |
|---|---|---|---|
| mslp, week 3 | −0.124 [+0.030] | −0.349 [0] | **+0.127 [+0.160]** |
| mslp, week 4 | −0.054 [+0.068] | −0.327 [0] | **+0.053 [+0.115]** |
| pr, week 3 | −0.233 [0] | −0.224 [0] | −0.342 [0] |
| pr, week 4 | −0.270 [0] | −0.282 [0] | −0.361 [0] |
| tas, week 3 | −0.315 [+0.001] | −0.420 [0] | −0.328 [+0.007] |
| tas, week 4 | −0.303 [+0.003] | −0.409 [0] | −0.346 [0] |

Mean quintile probability (bins 1→5, area-weighted, points with missing obs left out; this is why week-3 pr differs slightly from the earlier table) against the observed category frequency:

| | week 3 observed | live | ep88 | ep69 | week 4 observed | live | ep88 | ep69 |
|---|---|---|---|---|---|---|---|---|
| tas | .11 .15 .18 .21 .35 | .20 .15 .17 .20 .28 | .24 .14 .16 .19 .27 | .22 .14 .16 .19 .30 | .06 .12 .17 .20 .45 | .22 .15 .16 .19 .29 | .24 .15 .16 .19 .26 | .23 .14 .15 .19 .29 |
| pr | .16 .17 .19 .21 .22 | .30 .15 .16 .17 .22 | .28 .15 .16 .18 .23 | .37 .14 .15 .15 .18 | .18 .17 .18 .21 .21 | .31 .15 .16 .17 .22 | .28 .15 .16 .18 .24 | .37 .14 .14 .15 .19 |
| mslp | .16 .15 .13 .12 .44 | .26 .17 .16 .16 .25 | .31 .18 .15 .15 .22 | .17 .17 .16 .18 .32 | .19 .14 .13 .13 .41 | .27 .16 .14 .16 .28 | .31 .18 .15 .16 .20 | .19 .16 .16 .17 .32 |

Reading:
- Week 4 shows the same pattern as week 3. Epoch 69 is the only arm with positive MSLP skill as forecast. Blended with climatology, it scores +0.115 to +0.160, against +0.03 to +0.07 for live. Epoch 88 in gen2 is worst on MSLP and tas in both weeks.
- For pr and tas, no arm gets above zero in either week, with or without blending.
- All three arms share the same shift for tas and pr. They put 20–24% of the probability on the coldest tas quintile, where 6–11% verified, and 26–30% on the warmest, where 35–45% verified. They put 28–37% on the driest pr quintile, where 16–18% verified. The old pipeline shares this despite different ICs, forcing handling and checkpoint, so the cause is probably something all arms have in common: the CESM-based quintile thresholds relative to the observed climate, or the model's own climate. Tested in the next section.
- Still one init. Two weeks of one forecast are not independent evidence.

## Threshold check: do the CESM quintiles cause the shared shift? (2026-11-30)

`aiwq.threshold_check` (`pbs/threshold_check.pbs`, CSV `$W/threshold_check/20261022/threshold_check.csv`, ~6 min on 16 HTC cores). For each arm and week it:
- splits the ensemble-mean bias against the obs into the **offset**, CESM threshold median minus observed-climatology median, and the **anomaly error** left over (forecast anomaly from CESM's climate minus the observed anomaly from the observed climate). The median is the mean of the 0.4 and 0.6 edges. tas and pr are land only, mslp is global, and all are cos(lat) weighted;
- classifies the obs against the CESM thresholds as well as against the observed climatology;
- rescores the forecasts with their members classified against the observed climatology (`rpss_obsclim`). `rpss_cesm` repeats the production classification on the 1.5° grid as a control. It lands within about 0.03 of the production scores, the difference being regrid-then-classify vs classify-then-regrid.

Points where every observed quintile edge is equal (0 mm deserts) are left out, as AIWQ's `conditional_obs_probs` does. The AIWQ pr obs and observed quintiles are labelled `m` but hold mm per week (mean ~15), the same units as the CESM thresholds and the products. Nothing is rescaled.

Offset, CESM median minus observed median (tas K, pr mm/week, mslp Pa):

| | all | NH > 20°N | tropics | SH < 20°S |
|---|---|---|---|---|
| tas, week 3 | +1.37 | +2.29 | +1.03 | −0.63 |
| tas, week 4 | +1.59 | +2.61 | +0.96 | −0.26 |
| pr, week 3 | +0.32 | +0.61 | −1.43 | +1.84 |
| pr, week 4 | +0.46 | +0.50 | −0.51 | +1.59 |
| mslp, week 3 | −6 | +36 | +20 | −76 |
| mslp, week 4 | −15 | +16 | +11 | −72 |

tas bias = offset + anomaly error: week 3 live +1.10 = +1.37 − 0.28, ep88 +0.91 = +1.37 − 0.46, ep69 +1.05 = +1.37 − 0.33; week 4 live +0.78 = +1.59 − 0.81, ep88 +0.55 = +1.59 − 1.04, ep69 +0.66 = +1.59 − 0.94.

Category mix (bins 1→5, driest/coldest first):

| | obs vs observed clim | obs vs CESM | forecasts vs CESM (live / ep88 / ep69) | forecasts vs observed clim (live / ep88 / ep69) |
|---|---|---|---|---|
| tas, week 3 | .11 .15 .18 .21 .35 | .29 .17 .15 .15 .23 | .20…28 / .24…27 / .22…30 | .15…48 / .16…45 / .17…50 |
| tas, week 4 | .06 .12 .17 .20 .45 | .27 .13 .12 .17 .31 | .22…29 / .24…26 / .22…29 | .16…48 / .17…46 / .19…50 |
| pr, week 3 | .17 .18 .20 .22 .23 | .26 .18 .17 .19 .20 | .25…21 / .23…23 / .32…19 | .21…28 / .19…29 / .25…25 |
| pr, week 4 | .19 .18 .19 .22 .22 | .31 .16 .16 .17 .20 | .26…21 / .23…24 / .33…20 | .22…27 / .18…30 / .25…26 |
| mslp, week 3 | .16 .15 .13 .12 .44 | .16 .15 .16 .16 .37 | .26…25 / .31…22 / .17…32 | .25…30 / .29…26 / .19…38 |
| mslp, week 4 | .19 .14 .13 .13 .41 | .16 .19 .15 .17 .33 | .27…27 / .31…20 / .19…32 | .29…33 / .32…26 / .23…39 |

(forecast columns give the first…last bin.)

RPSS, production classification (control) → members classified against the observed climatology:

| | live | gen2 + ep88 | gen2 + ep69 |
|---|---|---|---|
| tas, week 3 | −0.332 → −0.275 | −0.436 → −0.288 | −0.345 → −0.321 |
| tas, week 4 | −0.319 → −0.282 | −0.423 → −0.337 | −0.361 → −0.381 |
| pr, week 3 | −0.203 → −0.193 | −0.193 → −0.172 | −0.314 → −0.227 |
| pr, week 4 | −0.246 → −0.198 | −0.258 → −0.215 | −0.340 → −0.234 |
| mslp, week 3 | −0.125 → −0.014 | −0.351 → −0.220 | +0.126 → +0.118 |
| mslp, week 4 | −0.054 → +0.041 | −0.329 → −0.201 | +0.052 → +0.083 |

Reading:
- **The thresholds cause the shift in the tas and pr category mix.** The CESM thresholds sit 1.4–1.6 K warmer than the observed climatology over land. Classified against them, the observed weeks themselves land 27–29% in the coldest bin and 26–31% in the driest. That is the same mix the forecasts have. Classified against the observed climatology, the forecasts move to 45–50% in the warmest tas bin (observed 35–45%) and 18–25% in the driest pr bin (observed 17–19%).
- **The thresholds do not explain the negative tas and pr scores.** Against the observed climatology, RPSS is still −0.17 to −0.38 in every arm. The forecasts have roughly the right overall mix but put it in the wrong places. They also miss 0.3–1.0 K of the observed warm anomaly over land.
- **MSLP does not depend on the thresholds.** The offsets are tens of Pa, against weekly anomalies of hundreds. The category mix barely changes between the two classifications. Live and epoch 88 put too much on low pressure in both. Epoch 69 stays the best arm either way.
- **The production frame is right only if the thresholds match CAMulator's climate at these dates.** Forecasts classified against CESM and obs against the observed climatology assume exactly that. The tas offset is warm in the NH (+2.3 to +2.6 K) and cool in the SH (−0.3 to −0.6 K). That pattern fits thresholds dated too early in the season (NH cooling, SH warming through November), but the +1 K in the tropics, where the seasonal cycle is small, does not. If the dates are off, production probabilities are biased cold in the NH for the model too. Tested in the next section: the dates are right. The thresholds' provenance is also unclear: the source folder lacks 2022–2024 and its 2021 zarr won't open.
- One init, two weeks.

## Threshold dates: lag scan (2026-11-30)

`aiwq.threshold_lag --training` (`pbs/threshold_lag.pbs`, ~4 min, CSV and figure in `$W/threshold_check/20261022/`). It shifts one weekly climatological median by −21 to +21 days against another and averages the difference over the four November weeks with observed climatology files (26 Oct – 16 Nov). The comparison has three sources:
- the CESM thresholds;
- AIWQ's observed climatology;
- CESM's own climatology from CAMulator's training data (`b.e21.CREDIT_climate_branch_1980`, 1995–2014). It is built the way `complete_20yr_quintiles` builds the thresholds: 7-day windows labelled by their first day, 20 years × [−4, −2, 0, 2, 4] days.

The thresholds' own source (the branch run's yearly zarrs on kjmayer's scratch) has been mostly purged, so the training data stands in for it. Reading the code (jaye's `5_category_edges_weekly.ipynb` and AI_WQ_package's `complete_20yr_quintiles`, which shifts the 7-day rolling mean by −6) shows each week labelled by its first day, the same Monday convention as AIWQ's observed climatology.

![lag scan](figs/threshold_lag_20261022.png)

| tas offset (K) | lag | all | NH | tropics | SH | land RMS |
|---|---|---|---|---|---|---|
| CESM thresholds − observed | 0 | +1.29 | +2.10 | +1.05 | −0.58 | 2.91 |
| | +6 | +0.77 | +0.77 | +0.83 | +0.69 | 2.41 |
| CESM training data − observed | 0 | +1.02 | +1.85 | +0.75 | −0.86 | 2.86 |
| | +6 | +0.49 | +0.52 | +0.53 | +0.32 | 2.35 |
| CESM thresholds − CESM training data | 0 | +0.27 | +0.25 | +0.30 | +0.29 | **0.74** |
| | +6 | −0.25 | −1.08 | +0.07 | +1.55 | 1.39 |

Reading:
- **The threshold dates are right.** Against their own model's climatology the thresholds line up best at lag 0, for tas (all three bands meet there, RMS 0.74 K) and for pr. The uniform +0.27 K is the warming from 1995–2014 to 2006–2025.
- **CESM's seasonal cycle runs about 6 days behind the observed one in November.** The training data needs the same +6 to +8 days as the thresholds to line up with the observed climatology. After that shift a uniform warm offset of ~0.5–0.8 K is left over land. So the NH-warm, SH-cool offset is CESM's own climate, not a labelling error.
- **For CAMulator the threshold frame is the right kind.** CAMulator is trained on this CESM run, so the thresholds describe its free-running climate. Production is consistent: forecasts against the CESM thresholds, obs against the observed climatology.
- **Open question: drift.** The forecasts start from observed GEFS states, and the SST is held at the observed snapshot, so by weeks 3–4 they may not have fully drifted into CESM's climate. The tas bias is +1.0 K (week 3) and +0.6 K (week 4), against a +1.4–1.6 K threshold offset. Part of the "anomaly error" (−0.3 to −1.0 K) may be incomplete drift rather than a missed anomaly. Incomplete drift reads as cold against free-run thresholds. Operational S2S systems handle this with lead-dependent hindcast climatologies. A CAMulator hindcast set (same ICs and forcing pipeline, past years) would give week-3 and week-4 thresholds that include the drift. One init can't separate the two.

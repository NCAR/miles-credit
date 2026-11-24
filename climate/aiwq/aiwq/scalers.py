"""Bridgescaler JSON for the CAMulator checkpoints the AIWQ pipeline runs.

``camulator_gen2.make_scaler`` writes the released (epoch 69) scaler, whose diagnostic list is fixed to that
model's 17 outputs. The checkpoint the live AIWQ pipeline uses (epoch 88 of ``wxformermod_sharp_SpatPS_pxshf``)
predicts 15 diagnostics with net radiative fluxes and was trained with the 2000-2012 gen1 statistics. This module
builds its scaler the same way: values copied unchanged from the gen1 mean/std NetCDF files, PS per grid point.

Usage::

    python -m aiwq.scalers --model ep88 --out scaler_ep88_spatial_PS.json \\
        --mean .../mean_6h_1980_Coupled_2000_2012_32lev_1.0deg_ERA5scaled_F32_Qtot_Mixed_Modal.nc \\
        --std  .../std_6h_1980_Coupled_2000_2012_32lev_1.0deg_ERA5scaled_F32_Qtot_Mixed_Modal.nc
"""

import argparse

import xarray as xr
from camulator_gen2.make_scaler import N_SAMPLES, SOURCE, SPATIAL_VARS, VARIABLES, _scaler

#: Diagnostics of epoch 88 (gen1 config ``subseasonal_KJM_AIWQ_v2.yml``), in model output order.
EP88_DIAGNOSTICS = [
    "PRECT",
    "TS",
    "CLDHGH",
    "CLDLOW",
    "CLDMED",
    "TAUX",
    "TAUY",
    "U10",
    "QFLX",
    "FSNS",
    "FLNS",
    "FSNT",
    "FLNT",
    "SHFLX",
    "LHFLX",
]

#: (field type, dimension) -> variable names for each model; prognostic and forcing lists are shared.
MODEL_VARIABLES = {
    "ep69": VARIABLES,
    "ep88": {**VARIABLES, ("diagnostic", "2d"): EP88_DIAGNOSTICS},
}


def build_scaler_dict(mean_path, std_path, variables, n_samples=N_SAMPLES):
    """Return ``{"input": {...}, "target": {...}}`` in ``bridgescaler.save_scaler_dict`` layout.

    Args:
        mean_path: gen1 mean NetCDF (PS per grid point, 3-D variables per level, the rest scalar).
        std_path: matching gen1 std NetCDF.
        variables: (field type, dimension) -> names, e.g. ``MODEL_VARIABLES["ep88"]``.
        n_samples: sample count recorded in the scaler (only used if it is refitted).

    Returns:
        dict: ``input`` holds what the model reads (prognostic and dynamic forcing), ``target`` what it predicts
        (prognostic and diagnostic), with keys sorted.
    """
    sections = {"input": {}, "target": {}}
    with xr.open_dataset(mean_path) as mean_ds, xr.open_dataset(std_path) as std_ds:
        for (field_type, dim), names in variables.items():
            for name in names:
                key = f"{SOURCE}/{field_type}/{dim}/{name}"
                sc = _scaler(mean_ds[name].values, std_ds[name].values, name in SPATIAL_VARS, n_samples)
                if field_type in ("prognostic", "dynamic_forcing"):
                    sections["input"][key] = sc
                if field_type in ("prognostic", "diagnostic"):
                    sections["target"][key] = sc
    return {section: {SOURCE: dict(sorted(entries.items()))} for section, entries in sections.items()}


def main(argv=None):
    from bridgescaler import save_scaler_dict

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", choices=sorted(MODEL_VARIABLES), required=True)
    parser.add_argument("--mean", required=True, help="gen1 mean NetCDF")
    parser.add_argument("--std", required=True, help="gen1 std NetCDF")
    parser.add_argument("--out", required=True, help="output scaler JSON")
    args = parser.parse_args(argv)
    save_scaler_dict(build_scaler_dict(args.mean, args.std, MODEL_VARIABLES[args.model]), args.out)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()

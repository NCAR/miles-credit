"""CLI parser definition and main entrypoint."""

import argparse
import sys
import textwrap

from credit.rollout_args import init_time_arg

from ._ask import _ask
from ._begin import _begin
from ._check import _check
from ._common import _setup_logging
from ._convert import _convert, _init
from ._plot import _metrics, _plot
from ._remote_setup import _remote_setup, positive_hours
from ._status import _status
from ._submit import _preprocess, _realtime, _rollout, _rollout_ensemble, _submit, _train


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="credit",
        description="CREDIT — AI-NWP model training and inference platform",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              credit init       --grid 0.25deg -o my_config.yml
              credit preprocess -c config.yml
              credit train      -c config.yml
              credit realtime -c config.yml --init-time 2024-01-15T00 --steps 40
              credit rollout  -c config.yml
              credit submit   --cluster casper  -c config.yml --gpus 1
              credit submit   --cluster casper  -c config.yml --mode rollout --jobs 10
              credit submit   --cluster casper  -c config.yml --mode realtime --init-time 2024-01-15T00
              credit submit   --cluster derecho -c config.yml --gpus 4 --nodes 2
              credit status
        """),
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    # ---- init ----
    p = sub.add_parser("init", help="Generate a starter config from a built-in template")
    p.add_argument(
        "--grid", choices=["0.25deg", "1deg"], default="0.25deg", help="Horizontal grid resolution (default: 0.25deg)"
    )
    p.add_argument(
        "--model",
        choices=["crossformer", "wxformer"],
        default="wxformer",
        help="Model architecture (default: wxformer)",
    )
    p.add_argument(
        "-o", "--output", default="config.yml", metavar="FILE", help="Output file path (default: config.yml)"
    )
    p.add_argument("--force", action="store_true", help="Overwrite existing output file")

    # ---- begin ----
    p = sub.add_parser("begin", help="Interactively create a starter CREDIT config")
    p.add_argument("-c", "--config", default=None, metavar="CONFIG", help="Config path (default: dated file in cwd)")

    # ---- check ----
    p = sub.add_parser(
        "check",
        help="Validate a config: resolve every type, block, and path it names",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            Validate a gen2 config without running anything.

            Resolves every registry key (model, trainer, loss, dataset_type,
            pre/postblock types), binds each block's `args` against its real
            constructor signature, cross-checks the channel layout against the
            model geometry, verifies the BaseLoss target-twin postblock chain,
            and checks that every file the config names exists.  Each finding
            comes with the fix where the fix is unambiguous.

            Exits 1 if any errors were found (add --strict to fail on warnings
            too), so it can gate a job submission:

              credit check -c config.yml && credit submit --cluster derecho -c config.yml

            Examples:
              credit check -c config.yml
              credit check -c config.yml --deep     # also construct model/blocks/loss
              credit check -c config.yml --json     # machine-readable output
        """),
    )
    p.add_argument("-c", "--config", required=True, metavar="CONFIG", help="Path to YAML config")
    p.add_argument(
        "--deep",
        action="store_true",
        help="Also instantiate the model, blocks, loss, and metrics. Needs the scaler JSON on disk "
        "and allocates the model on CPU.",
    )
    p.add_argument("--strict", action="store_true", help="Exit non-zero on warnings as well as errors")
    p.add_argument("--json", action="store_true", help="Emit findings as JSON instead of text")

    # ---- preprocess ----
    p = sub.add_parser("preprocess", help="Fit preprocessing scalers (BridgeScaler) over the training data")
    p.add_argument("-c", "--config", required=True, metavar="CONFIG", help="Path to YAML config")
    p.add_argument(
        "--backend", default="nccl", choices=["nccl", "gloo", "mpi"], help="Distributed backend (default: nccl)"
    )
    p.add_argument(
        "--from-stats",
        nargs=2,
        metavar=("MEAN_NC", "STD_NC"),
        default=None,
        help="Build the scalers from existing mean/std NetCDF files (e.g. a gen1 model's) instead of fitting them",
    )

    # ---- train ----
    p = sub.add_parser("train", help="Train a CREDIT v2 model")
    p.add_argument("-c", "--config", required=True, metavar="CONFIG", help="Path to YAML training config")
    p.add_argument(
        "--backend", default="nccl", choices=["nccl", "gloo", "mpi"], help="Distributed backend (default: nccl)"
    )

    # ---- rollout ----
    p = sub.add_parser("rollout", help="Batch forecast rollout to NetCDF")
    p.add_argument("-c", "--config", required=True, metavar="CONFIG", help="Path to YAML config")
    p.add_argument(
        "-m",
        "--mode",
        default=None,
        choices=["none", "ddp", "fsdp"],
        help="Distributed backend. Overrides inference.mode; use 'none' to run a single process without "
        "torchrun. Not the same as --run-mode (batch vs single forecasts) or 'credit submit --mode' (job type).",
    )
    p.add_argument("-p", "--procs", type=int, default=4, help="CPU workers for async NetCDF save (default: 4)")
    p.add_argument(
        "--run-mode",
        default=None,
        choices=["batch", "single"],
        dest="run_mode",
        help="Override inference.run_mode from config.",
    )
    p.add_argument(
        "--init-time",
        type=init_time_arg,
        default=None,
        metavar="ISO8601",
        dest="init_time",
        help="Single-forecast init time in naive UTC, e.g. 2020-06-01T00. "
        "Overrides inference.single_forecast.start_datetime and implies --run-mode single.",
    )
    p.add_argument(
        "--save-dir",
        default=None,
        metavar="DIR",
        dest="save_dir",
        help="Output directory. Overrides inference.save_forecast.",
    )
    p.add_argument(
        "--ensemble-size",
        type=int,
        default=None,
        metavar="N",
        dest="ensemble_size",
        help=argparse.SUPPRESS,  # not yet supported by gen2 rollout; rejected in _rollout
    )

    # ---- rollout-ensemble ----
    p = sub.add_parser(
        "rollout-ensemble",
        help="[deprecated] Submit N parallel PBS rollout jobs (see 'credit submit --mode rollout')",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            Deprecated — use 'credit submit --mode rollout --jobs N' instead.

            NOTE: per-job init-time subsetting is not yet implemented for gen2
            configs, so with --jobs N > 1 each job currently runs the FULL set
            of init times — N redundant copies, not a work split. Use --jobs 1
            until subsetting lands.

            Examples:
              credit rollout-ensemble --cluster casper -c config.yml --jobs 1 --dry-run
              credit rollout-ensemble --cluster casper -c config.yml --jobs 1
        """),
    )
    p.add_argument("-c", "--config", required=True, metavar="CONFIG", help="Path to v2 YAML config")
    p.add_argument(
        "--cluster",
        required=True,
        metavar="CLUSTER",
        help="Target HPC cluster (casper/derecho for PBS; any name for SLURM sites)",
    )
    p.add_argument(
        "--scheduler",
        default="pbs",
        choices=["pbs", "slurm"],
        help="Batch scheduler: pbs (default, qsub) or slurm (sbatch)",
    )
    p.add_argument("--jobs", type=int, default=1, metavar="N", help="Number of parallel jobs (default: 1)")
    p.add_argument("--gpus", type=int, default=None, metavar="N", help="GPUs per job")
    p.add_argument("--cpus", type=int, default=None, metavar="N", help="CPUs per job")
    p.add_argument("--mem", default=None, help="Memory per job (Casper default: scales with --gpus)")
    p.add_argument("--walltime", default=None, metavar="HH:MM:SS", help="Walltime per job")
    p.add_argument(
        "--account",
        metavar="ACCOUNT",
        help="PBS account code (default: pbs.project in the config, then $PBS_ACCOUNT)",
    )
    p.add_argument("--queue", metavar="QUEUE", help="PBS queue")
    p.add_argument(
        "--gpu-type",
        dest="gpu_type",
        default=None,
        help="Casper GPU type, e.g. a100_80gb/h100/v100 (default: any NVIDIA GPGPU)",
    )
    p.add_argument("--torchrun", default=None, metavar="PATH", help="Path to torchrun binary")
    p.add_argument(
        "--torchrun-args",
        dest="torchrun_args",
        default=None,
        metavar="ARGS",
        help="Extra flags for every torchrun launch, overriding pbs/slurm torchrun_args in the config. "
        "Use '=' since the value starts with '--', e.g. --torchrun-args=--numa-binding=node",
    )
    p.add_argument("--conda-env", dest="conda_env", default=None, metavar="PATH", help="Conda env path")
    p.add_argument("--dry-run", action="store_true", help="Print PBS scripts without submitting")

    # ---- realtime ----
    p = sub.add_parser("realtime", help="Operational realtime forecast (single init time)")
    p.add_argument("-c", "--config", required=True, metavar="CONFIG", help="Path to YAML config")
    p.add_argument("--init-time", required=True, metavar="YYYY-MM-DDTHH", help="Forecast initialisation time")
    p.add_argument("--steps", type=int, default=40, help="Number of autoregressive forecast steps (default: 40)")
    p.add_argument("--save-dir", metavar="DIR", help="Override output directory from config")
    p.add_argument("-m", "--mode", default="none", help="Distributed mode: none | ddp | fsdp (default: none)")
    p.add_argument("-p", "--procs", type=int, default=4, help="CPU workers for async NetCDF save (default: 4)")

    # ---- submit ----
    p = sub.add_parser(
        "submit",
        help="Generate and submit a PBS or SLURM training, rollout, or realtime job",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            Generate a PBS or SLURM batch script and optionally submit it
            (qsub for PBS, sbatch for SLURM).  Select with --scheduler.
            Use --dry-run to inspect the script before submitting.

            Modes:
              train      (default) Submit a training job.  Use --reload / --chain for
                         resuming and chaining multiple epochs across jobs.
              preprocess Submit a single job to fit preprocessing scalers.
              rollout    Submit N parallel PBS rollout jobs.  No afterok chain.
                         NOTE: per-job init-time subsetting is not yet
                         implemented for gen2 configs, so --jobs N > 1
                         currently submits N redundant full-range jobs
                         rather than splitting the work — use --jobs 1.
              realtime   Submit a single realtime forecast job.
                         Requires --init-time and --steps.

            Examples:
              credit submit --cluster casper  -c config.yml --gpus 1 --walltime 04:00:00
              credit submit --cluster derecho -c config.yml --gpus 4 --nodes 2 --dry-run
              credit submit --cluster casper  -c config.yml --mode train --reload
              credit submit --cluster derecho -c config.yml --mode train --chain 10
              credit submit --cluster casper  -c config.yml --mode preprocess
              credit submit --cluster casper  -c config.yml --mode rollout --jobs 1
              credit submit --cluster casper  -c config.yml --mode realtime --init-time 2024-01-15T00 --steps 40
              credit submit --cluster perlmutter -c config.yml --scheduler slurm --gpus 4 --nodes 2 --dry-run
        """),
    )
    p.add_argument("-c", "--config", required=True, metavar="CONFIG")
    p.add_argument(
        "--cluster",
        required=True,
        metavar="CLUSTER",
        help="Target HPC cluster (casper/derecho for PBS; any name for SLURM sites)",
    )
    p.add_argument(
        "--scheduler",
        default="pbs",
        choices=["pbs", "slurm"],
        help="Batch scheduler: pbs (default, qsub) or slurm (sbatch)",
    )
    p.add_argument(
        "--mode",
        dest="submit_mode",
        default="train",
        choices=["train", "preprocess", "rollout", "realtime"],
        help="Submission mode: train (default), preprocess, rollout, or realtime",
    )
    p.add_argument("--gpus", type=int, default=None, metavar="N", help="GPUs per node")
    p.add_argument("--nodes", type=int, default=None, metavar="N", help="Number of nodes, derecho only")
    p.add_argument("--cpus", type=int, default=None, metavar="N", help="CPUs per node")
    p.add_argument(
        "--mem",
        default=None,
        help="Memory per node, or 'auto' to size train/preprocess jobs from the config (Casper default: scales with --gpus)",
    )
    p.add_argument("--walltime", default=None, metavar="HH:MM:SS", help="Job walltime")
    p.add_argument(
        "--account",
        metavar="ACCOUNT",
        help="Account to charge (default: pbs.project in the config, then $PBS_ACCOUNT; $SLURM_ACCOUNT for SLURM)",
    )
    p.add_argument("--queue", metavar="QUEUE", help="PBS queue (SLURM partition)")
    p.add_argument(
        "--constraint",
        metavar="LIST",
        default=None,
        help="SLURM node constraint (-C), e.g. 'gpu' on Perlmutter. Switches GPU requests to --gpus-per-node.",
    )
    p.add_argument("--qos", metavar="QOS", default=None, help="SLURM quality of service (-q), e.g. 'regular'/'debug'")
    p.add_argument(
        "--gpu-type",
        dest="gpu_type",
        default=None,
        help="GPU type, e.g. a100_80gb/h100/v100 (Casper default: any NVIDIA GPGPU)",
    )
    p.add_argument("--torchrun", default=None, metavar="PATH", help="Path to torchrun binary")
    p.add_argument(
        "--torchrun-args",
        dest="torchrun_args",
        default=None,
        metavar="ARGS",
        help="Extra flags for every torchrun launch, overriding pbs/slurm torchrun_args in the config. "
        "Use '=' since the value starts with '--', e.g. --torchrun-args=--numa-binding=node",
    )
    p.add_argument("--conda-env", dest="conda_env", default=None, metavar="PATH", help="Conda environment path")
    p.add_argument(
        "--launcher",
        choices=["mpiexec", "pbsdsh"],
        default="mpiexec",
        help="Multi-node launcher, derecho only (default: mpiexec). "
        "'pbsdsh' spawns one torchrun per node via PBS Pro's task launcher and runs NCCL "
        "over the libfabric module; single-node jobs always use torchrun --standalone.",
    )
    p.add_argument("--dry-run", action="store_true", help="Print the PBS script without submitting")
    p.add_argument(
        "--jobs",
        type=int,
        default=1,
        metavar="N",
        help="Parallel PBS rollout jobs for --mode rollout (default: 1). "
        "N>1 currently submits N redundant full-range jobs — per-job subsetting isn't implemented yet.",
    )
    p.add_argument(
        "--init-time", dest="init_time", default=None, metavar="YYYY-MM-DDTHH", help="Init time for --mode realtime"
    )
    p.add_argument("--steps", type=int, default=40, metavar="N", help="Autoregressive steps for --mode realtime")
    p.add_argument(
        "--reload",
        action="store_true",
        help="(train mode) Resume from checkpoint: patch load_weights/optimizer/scaler/scheduler/reload_epoch",
    )
    p.add_argument(
        "--chain",
        type=int,
        default=None,
        metavar="N",
        help="(train mode) Submit N jobs in sequence using PBS afterok dependencies.",
    )

    # ---- status ----
    p = sub.add_parser(
        "status",
        help="List submitted runs and their scheduler state",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            List the runs recorded by 'credit submit' (the ledger in
            $CREDIT_HOME/runs/index.jsonl, default ~/.credit) with the live
            scheduler state of each job, or show one run in detail.

            Examples:
              credit status
              credit status train-20261030T153207-a1b2
              credit status --json
        """),
    )
    p.add_argument("run_id", nargs="?", default=None, metavar="RUN_ID", help="Show one run in detail")
    p.add_argument("--json", action="store_true", help="Emit JSON instead of text")

    # ---- remote-setup ----
    p = sub.add_parser(
        "remote-setup",
        help="Choose the folders credit-mcp may read and write on this host",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            Write ~/.credit/remote.yaml, the policy that limits what credit-mcp
            (through `python -m credit.remote`) can read, list and write here.
            Until it exists, only the runs already in the ledger are served.
            Secret redaction and the audit log are on unless turned off.
            Optional GPU-hour budgets limit what credit-mcp may submit.

            Examples:
              credit remote-setup
              credit remote-setup --root /glade/work/$USER/CREDIT_runs --yes
              credit remote-setup --max-gpu-hours-per-plan 200 --max-gpu-hours-per-day 1000
              credit remote-setup --show
        """),
    )
    p.add_argument("--root", action="append", metavar="DIR", help="Folder to allow (repeatable)")
    p.add_argument("--yes", action="store_true", help="Don't prompt; use --root or the suggested folders")
    p.add_argument("--show", action="store_true", help="Print the current policy and exit")
    p.add_argument("--no-redact", action="store_true", dest="no_redact", help="Don't mask secrets in returned text")
    p.add_argument("--no-audit", action="store_true", dest="no_audit", help="Don't keep ~/.credit/audit.jsonl")
    p.add_argument(
        "--max-gpu-hours-per-plan",
        type=positive_hours,
        default=None,
        metavar="H",
        help="Above this many GPU-hours a person must type the GPU-hours to confirm a submit",
    )
    p.add_argument(
        "--max-gpu-hours-per-day",
        type=positive_hours,
        default=None,
        metavar="H",
        help="At most this many GPU-hours submitted in any 24 hours (no override)",
    )
    p.add_argument("--policy-file", default=None, dest="policy_file", help=argparse.SUPPRESS)

    # ---- plot ----
    p = sub.add_parser(
        "plot",
        help="Quick global map: truth vs prediction from a saved checkpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            Load a checkpoint, run one forward pass on a validation sample, and
            produce a 3-panel global map (truth | prediction | difference).

            Examples:
              credit plot -c config.yml --field VAR_2T --denorm
              credit plot -c config.yml --field VAR_2T SP --level 5 --denorm
              credit plot -c config.yml --field SP --checkpoint /path/to/checkpoint.pt --denorm
        """),
    )
    p.add_argument("-c", "--config", required=True, metavar="CONFIG", help="Training config YAML")
    p.add_argument(
        "--field",
        nargs="+",
        required=True,
        metavar="VAR",
        help="Variable name(s) to plot: a data.source name, or a full key such as ERA5/prognostic/2d/VAR_2T",
    )
    p.add_argument("--level", type=int, default=0, metavar="IDX", help="Level index for 3-D variables (default: 0)")
    p.add_argument(
        "--checkpoint", default=None, metavar="PATH", help="Checkpoint file (default: <save_loc>/checkpoint.pt)"
    )
    p.add_argument(
        "--sample-date", default=None, metavar="YYYY-MM-DDTHH", dest="sample_date", help="Validation sample init time"
    )
    p.add_argument("--output-dir", default=None, metavar="DIR", dest="output_dir", help="Where to save plots")
    p.add_argument(
        "--denorm",
        action="store_true",
        help="Show physical units: runs the inverse scaler in postblocks.per_step, or inverts an "
        "era5_normalizer preblock. Plots the first sample and output time step.",
    )

    # ---- ask ----
    p = sub.add_parser(
        "ask",
        help="Ask the CREDIT AI assistant a question",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            Ask the CREDIT AI assistant anything about training, config, or debugging.

            Provider priority (first key found wins):
              ANTHROPIC_API_KEY  → Claude (agent mode with file/bash tools)
              OPENAI_API_KEY     → GPT-4o
              GOOGLE_API_KEY     → Gemini 1.5 Pro  (free for NCAR)
              GROQ_API_KEY       → Llama 3 Instant (free tier)
              OPENROUTER_API_KEY → Qwen3-Next-80B  (free tier, thinking mode)

            Examples:
              credit ask "why is my training loss stuck at 2.5?"
              credit ask -c config.yml "why did my training run crash?"
        """),
    )
    p.add_argument("question", nargs="+", metavar="QUESTION", help="Your question")
    p.add_argument("-c", "--config", default=None, metavar="CONFIG", help="Optional config YAML for context")
    p.add_argument(
        "--provider",
        default=None,
        choices=["anthropic", "openai", "gemini", "groq", "openrouter"],
        help="Force a specific LLM provider",
    )
    p.add_argument("--max-turns", type=int, default=20, dest="max_turns", help="Max agentic turns (default: 20)")

    # ---- convert ----
    p = sub.add_parser(
        "convert",
        help="Interactively convert a v1 config to v2",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            Convert a v1 CREDIT config to v2 format.

            Automatic changes:
              - trainer.type: era5 → era5-gen2
              - data: flat V1 schema → nested V2 source schema
              - data.forecast_len: +1  (v2 semantics: 1 = single step, v1 used 0)
              - data.valid_forecast_len: +1

            Interactive prompts for new v2 features:
              - EMA (exponential moving average of weights)
              - TensorBoard logging
              - Ensemble settings (kept if detected)
              - PBS / job settings (account, conda env, nodes, walltime, ...)

            Example:
              credit convert -c old_model.yml          # saves to old_model_gen2.yml
              credit convert -c old_model.yml -o new.yml
        """),
    )
    p.add_argument("-c", "--config", required=True, metavar="CONFIG", help="v1 config YAML to convert")
    p.add_argument("-o", "--output", default=None, metavar="OUTPUT", help="Output path (default: <input>_gen2.yml)")
    p.add_argument("-y", "--defaults", action="store_true", help="Accept all defaults non-interactively")
    p.add_argument(
        "--level-coord",
        default=None,
        dest="level_coord",
        metavar="NAME",
        help="Vertical coordinate name in data files (e.g. 'level', 'pressure_level')",
    )

    # ---- metrics ----
    p = sub.add_parser(
        "metrics",
        help="WeatherBench2-style evaluation: RMSE, ACC, and scorecard plots",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=textwrap.dedent("""\
            Run WeatherBench2-style verification on CREDIT forecast output.

            Input modes (one required):
              --csv     Directory of per-init CSV files (fast path, already scored)
              --netcdf  Directory of forecast netCDF files (full scoring pipeline)

            Examples:
              credit metrics --netcdf /path/to/forecasts --out scores.csv
              credit metrics --csv /path/to/csv_dir --plot figures/ --label WXFormer-v2
        """),
    )
    input_group = p.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--csv", type=str, metavar="DIR", help="Directory of per-init metrics CSVs")
    input_group.add_argument("--netcdf", type=str, metavar="DIR", help="Directory of forecast netCDFs")
    p.add_argument("--era5", type=str, default=None, metavar="GLOB", help="Glob pattern for ERA5 zarr files")
    p.add_argument("--clim", type=str, default=None, metavar="FILE", help="ERA5 climatology netCDF for true ACC")
    p.add_argument("--out", type=str, default="wb2_scores.csv", metavar="FILE", help="Output scores CSV")
    p.add_argument("--lead-time-hours", type=int, default=6, dest="lead_time_hours", help="Hours per forecast step")
    p.add_argument(
        "--max-inits", type=int, default=None, dest="max_inits", metavar="N", help="Limit number of init dates"
    )
    p.add_argument(
        "--plot", type=str, default=None, metavar="DIR", dest="plot_dir", help="Generate WB2 scorecard figures here"
    )
    p.add_argument("--label", type=str, default="CREDIT", help="Model label for plot legends")
    p.add_argument("--no-refs", action="store_true", dest="no_refs", help="Omit reference model lines from plots")
    p.add_argument("--workers", type=int, default=None, help="Parallel workers for --netcdf mode")
    p.add_argument("-v", "--verbose", action="store_true")

    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(0)

    _setup_logging()

    dispatch = {
        "init": _init,
        "begin": _begin,
        "check": _check,
        "preprocess": _preprocess,
        "train": _train,
        "rollout": _rollout,
        "rollout-ensemble": _rollout_ensemble,
        "realtime": _realtime,
        "submit": _submit,
        "status": _status,
        "remote-setup": _remote_setup,
        "convert": _convert,
        "plot": _plot,
        "ask": _ask,
        "metrics": _metrics,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()

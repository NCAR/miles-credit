"""PBS job submission and training/rollout/realtime command handlers."""

import argparse
import copy
import datetime
import math
import os
import re
import shlex
import sys
import textwrap

import yaml

from credit.config_paths import resolve_path
from credit.pbs import DERECHO_MPICH_GTL_FIX, PBSDSH_DERECHO_MODULES, _pbsdsh_launch_block

from ._common import (
    _PBS_DEFAULTS,
    _SLURM_CLUSTER_DEFAULTS,
    _SLURM_DEFAULTS,
    _repo_root,
    _nonblank,
    _resolve_torchrun,
    auto_mem,
    casper_mem,
    queue_cluster_error,
    torchrun_args_error,
)
from ._convert import _write_job_config, _write_reload_config

logger = __import__("logging").getLogger(__name__)


def _train(args: argparse.Namespace) -> None:
    print("Starting credit train: loading imports ...", file=sys.stderr, flush=True)
    from credit.applications.train_gen2 import main_cli

    sys.argv = ["credit-train", "-c", args.config, "--backend", args.backend]
    main_cli()


def _preprocess(args: argparse.Namespace) -> None:
    print("Starting credit preprocess: loading imports ...", file=sys.stderr, flush=True)
    from credit.applications.preprocess import main

    sys.argv = ["credit-preprocess", "-c", args.config, "--backend", args.backend]
    if getattr(args, "from_stats", None):
        sys.argv += ["--from-stats", *args.from_stats]
    main()


def _rollout(args: argparse.Namespace) -> None:
    from credit.rollout_args import check_rollout_flags

    if getattr(args, "ensemble_size", None) is not None:
        sys.exit(
            "credit rollout: error: --ensemble-size is not supported by gen2 rollout yet. "
            "Run members separately (e.g. with --noise-scale for SDL models)."
        )
    try:
        check_rollout_flags(getattr(args, "run_mode", None), getattr(args, "init_time", None))
    except ValueError as exc:
        sys.exit(f"credit rollout: error: {exc}")

    print("Starting credit rollout: loading imports ...", file=sys.stderr, flush=True)
    from credit.applications.rollout_gen2 import main

    argv = ["credit-rollout", "-c", args.config, "-p", str(args.procs)]
    for flag, value in (
        ("--run-mode", getattr(args, "run_mode", None)),
        ("--init-time", getattr(args, "init_time", None)),
        ("--save-dir", getattr(args, "save_dir", None)),
        ("--mode", getattr(args, "mode", None)),
    ):
        if value is not None:
            argv += [flag, value]
    sys.argv = argv
    main()


def _realtime(args: argparse.Namespace) -> None:
    print("Starting credit realtime: loading imports ...", file=sys.stderr, flush=True)
    from credit.applications.rollout_realtime_gen2 import main

    argv = [
        "credit-realtime",
        "-c",
        args.config,
        "--init-time",
        args.init_time,
        "--steps",
        str(args.steps),
        "-m",
        args.mode,
        "-p",
        str(args.procs),
    ]
    if args.save_dir:
        argv += ["--save-dir", args.save_dir]
    sys.argv = argv
    main()


def _load_pbs_config(config_path: str) -> dict:
    """Return the ``pbs:`` section from a YAML config file."""
    with open(config_path) as f:
        conf = yaml.safe_load(f)

    pbs = conf.get("pbs") or {}
    if not pbs:
        print(
            f"ERROR: config '{config_path}' is missing a required 'pbs:' section.\n"
            "Add a pbs: block — see config/example-v2026.1.0.yml for reference.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not (pbs.get("conda") or pbs.get("conda_env")):
        print(
            "ERROR: pbs.conda is required but not set in the config.\n"
            "Specify the conda environment name or full path, e.g.:\n"
            "  pbs:\n"
            "    conda: /glade/u/home/$USER/.conda/envs/credit-casper",
            file=sys.stderr,
        )
        sys.exit(1)

    return pbs


# Shown in --dry-run output when no account resolves; a real submit exits instead.
_UNSET_ACCOUNT = "<UNSET>"


def _resolve_pbs_opts(args: argparse.Namespace, pbs_cfg: dict) -> argparse.Namespace:
    """Return a copy of *args* with None fields filled from *pbs_cfg* then cluster defaults."""
    r = copy.copy(args)

    def _first(*vals):
        for v in vals:
            if v is not None:
                return v
        return None

    is_casper = args.cluster == "casper"
    d = _PBS_DEFAULTS["casper" if is_casper else "derecho"]

    r.account = _first(
        _nonblank(args.account),
        _nonblank(pbs_cfg.get("project")) or _nonblank(pbs_cfg.get("account")),
        _nonblank(os.environ.get("PBS_ACCOUNT")),
        d["account"],
    )
    if not r.account:
        how = (
            "Set one of (highest priority first):\n"
            "  credit submit --account <PROJECT> ...\n"
            "  pbs:\n    project: <PROJECT>      # in the config\n"
            "  export PBS_ACCOUNT=<PROJECT>"
        )
        if getattr(args, "dry_run", False):
            # A preview shouldn't need an account; show a placeholder and say how to set one.
            print(f"WARNING: no PBS account; the preview shows {_UNSET_ACCOUNT}. {how}", file=sys.stderr)
            r.account = _UNSET_ACCOUNT
        else:
            print(f"ERROR: no PBS account to charge. {how}", file=sys.stderr)
            sys.exit(1)
    r.walltime = _first(args.walltime, pbs_cfg.get("walltime"), d["walltime"])
    r.gpus = int(_first(args.gpus, pbs_cfg.get("ngpus") or pbs_cfg.get("gpus"), d["gpus"]))
    r.nodes = int(_first(args.nodes, pbs_cfg.get("nodes"), d["nodes"]))
    r.cpus = int(_first(args.cpus, pbs_cfg.get("ncpus") or pbs_cfg.get("cpus"), d["cpus"]))
    pbs_server = "casper-pbs" if is_casper else "desched1"
    raw_queue = _first(args.queue, pbs_cfg.get("queue"), d["queue"])
    # A pbs block written for the other machine (Derecho's 'main' on Casper, say)
    # generates a script that qsub only rejects at submission time — catch it here.
    err = queue_cluster_error(raw_queue, args.cluster)
    if err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)
    r.queue = raw_queue if "@" in raw_queue else f"{raw_queue}@{pbs_server}"
    r.gpu_type = _first(args.gpu_type, pbs_cfg.get("gpu_type"), d["gpu_type"])
    # On Casper the memory ask scales with the fraction of the node's GPUs in use
    # (64GB for one GPU up to the whole node's memory for all of them); an explicit
    # --mem / pbs.mem always wins.  ``auto`` (from either) sizes it from the config instead.
    fallback_mem = casper_mem(r.gpus, r.gpu_type) if is_casper else d["mem"]
    cli_mem = None if _is_auto(args.mem) else args.mem
    pbs_mem = None if _is_auto(pbs_cfg.get("mem")) else pbs_cfg.get("mem")
    if cli_mem is None and (_is_auto(args.mem) or _is_auto(pbs_cfg.get("mem"))):
        # Rollout / realtime (and an inestimable config) keep the configured or default request.
        pbs_mem = _auto_mem_request(args, r) or pbs_mem
    r.mem = _first(cli_mem, pbs_mem, fallback_mem)
    r.conda_env = _first(args.conda_env, pbs_cfg.get("conda") or pbs_cfg.get("conda_env"))
    r.torchrun_args = _resolve_torchrun_args(args, pbs_cfg, "pbs")
    r.job_name = pbs_cfg.get("job_name", d["job_name"])
    # Multi-node Derecho jobs under mpiexec run python directly, with no torchrun to take the flags.
    if not is_casper and r.nodes > 1 and r.torchrun_args and not _use_pbsdsh(r):
        logger.warning(
            "torchrun_args (%s) is ignored: multi-node Derecho jobs launch with mpiexec, not torchrun. "
            "Use --launcher pbsdsh to apply it.",
            r.torchrun_args,
        )
    return r


def _is_auto(mem) -> bool:
    return str(mem).strip().lower() == "auto"


def _auto_mem_request(args: argparse.Namespace, r: argparse.Namespace) -> str | None:
    """Resolve ``pbs.mem: auto`` from the config (train / preprocess); None means use the default."""
    mode = getattr(args, "submit_mode", "train")
    if mode not in ("train", "preprocess"):
        return None
    try:
        with open(args.config) as f:
            conf = yaml.safe_load(f) or {}
    except Exception:  # noqa: BLE001 — an unreadable config is reported elsewhere
        return None
    # Preprocess only fits scalers on the training data, so it has no validation loader.
    estimate = auto_mem(conf, args.cluster, r.gpus, r.gpu_type, include_validation=mode == "train")
    if estimate is None:
        logger.warning("mem: auto — nothing to estimate memory from in the config; using the default request.")
        return None
    if estimate.exceeds_node:
        logger.warning(
            "Memory (mem: auto): %s = %s. The job likely needs more than one node offers; "
            "reduce trainer.train_batch_size, thread_workers or prefetch_factor, or use fewer levels.",
            estimate.mem,
            estimate.explanation,
        )
    else:
        logger.info("Memory (mem: auto): %s = %s.", estimate.mem, estimate.explanation)
    return estimate.mem


# ---------------------------------------------------------------------------
# SLURM support (mirrors the PBS helpers above)
# ---------------------------------------------------------------------------


def _load_slurm_config(config_path: str) -> dict:
    """Return the ``slurm:`` section from a YAML config, falling back to ``pbs:``."""
    with open(config_path) as f:
        conf = yaml.safe_load(f)

    slurm = conf.get("slurm") or conf.get("pbs") or {}
    if not slurm:
        print(
            f"ERROR: config '{config_path}' is missing a required 'slurm:' (or 'pbs:') section.\n"
            "Add a slurm: block with at least a conda env and partition.",
            file=sys.stderr,
        )
        sys.exit(1)

    if not (slurm.get("conda") or slurm.get("conda_env")):
        print(
            "ERROR: slurm.conda is required but not set in the config.\n"
            "Specify the conda environment name or full path, e.g.:\n"
            "  slurm:\n"
            "    conda: /home/$USER/.conda/envs/credit",
            file=sys.stderr,
        )
        sys.exit(1)

    return slurm


def _as_list(val) -> list:
    """Normalize a str / list / None env-setup value to a list of shell lines."""
    if not val:
        return []
    if isinstance(val, str):
        return [val]
    return list(val)


def _resolve_torchrun_args(args: argparse.Namespace, sched_cfg: dict, block: str):
    """Return ``--torchrun-args`` if given, else the config block's ``torchrun_args``.

    Exits with an error when the config value is neither a string nor a list of strings.
    """
    val = getattr(args, "torchrun_args", None)
    if val is None:
        val = sched_cfg.get("torchrun_args")
    err = torchrun_args_error(val)
    if err:
        print(f"ERROR: {block}.{err}", file=sys.stderr)
        sys.exit(1)
    return val


def _torchrun_extra(args: argparse.Namespace) -> str:
    """Return the extra ``torchrun`` flags (``torchrun_args``) as a leading-space string, or ``""``.

    ``torchrun_args`` comes from ``--torchrun-args`` or the ``slurm:`` / ``pbs:`` config block.
    A string is inserted verbatim, so it can hold several flags (``"--numa-binding=node
    --max-restarts=0"``). A list is shell-quoted, so each element stays one argument even
    with spaces or shell metacharacters. The Derecho multi-node ``mpiexec`` path runs
    python directly and ignores it.
    """
    val = getattr(args, "torchrun_args", None)
    if not val:
        return ""
    flags = val.strip() if isinstance(val, str) else shlex.join(val)
    return f" {flags}" if flags else ""


def _resolve_slurm_opts(args: argparse.Namespace, slurm_cfg: dict) -> argparse.Namespace:
    """Return a copy of *args* with None fields filled from *slurm_cfg* then defaults."""
    r = copy.copy(args)

    def _first(*vals):
        for v in vals:
            if v is not None:
                return v
        return None

    # Layer any per-cluster overrides (e.g. Perlmutter) on top of the generic defaults.
    d = {**_SLURM_DEFAULTS, **_SLURM_CLUSTER_DEFAULTS.get(getattr(args, "cluster", ""), {})}
    r.account = _first(
        _nonblank(args.account),
        _nonblank(slurm_cfg.get("project")) or _nonblank(slurm_cfg.get("account")),
        _nonblank(os.environ.get("SLURM_ACCOUNT")),
        d["account"],
    )
    r.walltime = _first(args.walltime, slurm_cfg.get("walltime"), d["walltime"])
    r.gpus = int(_first(args.gpus, slurm_cfg.get("ngpus") or slurm_cfg.get("gpus"), d["gpus"]))
    r.nodes = int(_first(args.nodes, slurm_cfg.get("nodes"), d["nodes"]))
    r.cpus = int(_first(args.cpus, slurm_cfg.get("ncpus") or slurm_cfg.get("cpus"), d["cpus"]))
    # ``auto`` is PBS-only; on SLURM it means the site default.
    slurm_mem = slurm_cfg.get("mem")
    r.mem = _first(*(None if _is_auto(m) else m for m in (args.mem, slurm_mem)), d["mem"])
    # --queue doubles as the SLURM partition selector.
    r.partition = _first(args.queue, slurm_cfg.get("partition") or slurm_cfg.get("queue"), d["partition"])
    r.queue = r.partition
    r.constraint = _first(getattr(args, "constraint", None), slurm_cfg.get("constraint"), d["constraint"])
    r.qos = _first(getattr(args, "qos", None), slurm_cfg.get("qos"), d["qos"])
    r.gpu_type = _first(args.gpu_type, slurm_cfg.get("gpu_type"), d["gpu_type"])
    r.conda_env = _first(args.conda_env, slurm_cfg.get("conda") or slurm_cfg.get("conda_env"))
    r.torchrun_args = _resolve_torchrun_args(args, slurm_cfg, "slurm")
    r.job_name = slurm_cfg.get("job_name", d["job_name"])
    # ``modules`` falls back to the per-cluster default (e.g. Perlmutter's NCCL
    # module) when the config does not set it.  ``env_setup`` *extends* the
    # per-cluster default (e.g. Perlmutter's NCCL/libfabric exports) so a config
    # can add its own lines (NCCL_DEBUG, etc.) without dropping the defaults.
    r.modules = _first(slurm_cfg.get("modules"), d.get("modules"))
    r.env_setup = _as_list(d.get("env_setup")) + _as_list(slurm_cfg.get("env_setup")) or None

    # Perlmutter (NERSC) GPU allocations must charge a ``_g`` account.
    if getattr(args, "cluster", "") == "perlmutter" and r.account and not r.account.endswith("_g"):
        logger.info("Perlmutter GPU jobs require a *_g account; charging %s_g", r.account)
        r.account = f"{r.account}_g"
    return r


def _slurm_gres(args: argparse.Namespace) -> str:
    """Return a ``--gres=gpu:...`` value, pinned to a GPU type when requested."""
    if getattr(args, "gpu_type", None):
        return f"gpu:{args.gpu_type}:{args.gpus}"
    return f"gpu:{args.gpus}"


def _slurm_gpu_lines(args: argparse.Namespace) -> list:
    """Return the ``#SBATCH`` lines that request GPUs and any constraint/qos.

    Sites that set a ``constraint`` (e.g. Perlmutter's ``-C gpu``) reject
    ``--gres=gpu:N`` and must request GPUs with ``--gpus-per-node``; generic
    SLURM sites fall back to the portable ``--gres`` form.
    """
    lines = []
    constraint = getattr(args, "constraint", None)
    if constraint:
        lines.append(f"#SBATCH --constraint={constraint}")
    qos = getattr(args, "qos", None)
    if qos:
        lines.append(f"#SBATCH --qos={qos}")
    if constraint:
        lines.append(f"#SBATCH --gpus-per-node={args.gpus}")
    else:
        lines.append(f"#SBATCH --gres={_slurm_gres(args)}")
    return lines


def _slurm_directives(args: argparse.Namespace, job_name: str, save_loc: str = None, depend_on: str = None) -> str:
    """Return the ``#SBATCH`` header block for a job."""
    lines = ["#!/bin/bash -l", f"#SBATCH --job-name={job_name}"]
    if getattr(args, "account", None):
        lines.append(f"#SBATCH --account={args.account}")
    if getattr(args, "partition", None):
        lines.append(f"#SBATCH --partition={args.partition}")
    lines += [
        f"#SBATCH --nodes={args.nodes}",
        "#SBATCH --ntasks-per-node=1",
    ]
    lines += _slurm_gpu_lines(args)
    lines.append(f"#SBATCH --cpus-per-task={args.cpus}")
    if getattr(args, "mem", None):
        lines.append(f"#SBATCH --mem={args.mem}")
    lines.append(f"#SBATCH --time={args.walltime}")
    if save_loc:
        logs_dir = os.path.join(os.path.expandvars(save_loc), "logs")
        os.makedirs(logs_dir, exist_ok=True)
        lines.append(f"#SBATCH --output={logs_dir}/%x-%j.out")
    if depend_on:
        lines.append(f"#SBATCH --dependency=afterok:{depend_on}")
    return "\n".join(lines)


def _slurm_env(args: argparse.Namespace) -> str:
    """Return the ``module load`` / ``conda activate`` / extra env lines."""
    lines = ["source ~/.bashrc"]
    modules = getattr(args, "modules", None)
    if modules:
        if isinstance(modules, (list, tuple)):
            modules = " ".join(str(m) for m in modules)
        lines.append(f"module load {modules}")
    if getattr(args, "conda_env", None):
        lines.append(f"conda activate {args.conda_env}")
    env_setup = getattr(args, "env_setup", None)
    if env_setup:
        if isinstance(env_setup, str):
            env_setup = [env_setup]
        lines.extend(str(x) for x in env_setup)
    return "\n".join(lines)


def _slurm_torchrun(args: argparse.Namespace) -> str:
    """Return the torchrun path: ``--torchrun`` if given, else the configured conda env's."""
    return getattr(args, "torchrun", None) or _resolve_torchrun(getattr(args, "conda_env", None))


def _slurm_launch(args: argparse.Namespace, torchrun: str, app: str, app_args: str = "") -> str:
    """Return the torchrun launch command for single- or multi-node SLURM jobs."""
    extra = f" {app_args}" if app_args else ""
    tr_extra = _torchrun_extra(args)
    if args.nodes == 1:
        return textwrap.dedent(f"""\
            {torchrun} --standalone --nnodes=1 --nproc-per-node=${{NGPUS}}{tr_extra} \\
                ${{REPO}}/{app} -c ${{CONFIG}}{extra}""")
    return textwrap.dedent(f"""\
        nodes_arr=( $( scontrol show hostnames "$SLURM_JOB_NODELIST" ) )
        head_node="${{nodes_arr[0]}}"
        head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address | awk '{{print $1}}')
        echo "Head node : ${{head_node_ip}}"

        srun {torchrun} \\
            --nnodes={args.nodes} \\
            --nproc-per-node=${{NGPUS}}{tr_extra} \\
            --rdzv-id="$SLURM_JOB_ID" \\
            --rdzv-backend=c10d \\
            --rdzv-endpoint="${{head_node_ip}}:29500" \\
            ${{REPO}}/{app} -c ${{CONFIG}}{extra}""")


def _build_slurm_script(
    args: argparse.Namespace,
    config: str,
    repo: str,
    account: str = None,
    depend_on: str = None,
    save_loc: str = None,
) -> str:
    """Return a SLURM batch script string for a training job."""
    if account is not None:
        args = copy.copy(args)
        args.account = account
    directives = _slurm_directives(args, args.job_name, save_loc=save_loc, depend_on=depend_on)
    env = _slurm_env(args)
    torchrun = _slurm_torchrun(args)
    launch = _slurm_launch(args, torchrun, "credit/applications/train_gen2.py")
    return (
        f"{directives}\n\n"
        f"{env}\n\n"
        f"REPO={repo}\n"
        f"CONFIG={config}\n"
        f"NGPUS={args.gpus}\n\n"
        f'echo "Config    : ${{CONFIG}}"\n'
        f'echo "Nodes     : {args.nodes}  GPUs/node: {args.gpus}"\n'
        f'echo "Total GPUs: $(( {args.nodes} * {args.gpus} ))"\n'
        f"cd ${{REPO}}\n\n"
        f"{launch}\n"
    )


def _build_realtime_slurm_script(
    args: argparse.Namespace,
    config: str,
    repo: str,
    init_time: str,
    steps: int,
    save_loc: str = None,
) -> str:
    """Return a SLURM script that runs a single realtime forecast."""
    job_name = getattr(args, "job_name", "credit_realtime")
    directives = _slurm_directives(args, job_name, save_loc=save_loc)
    env = _slurm_env(args)
    torchrun = _slurm_torchrun(args)
    launch = _slurm_launch(
        args,
        torchrun,
        "credit/applications/rollout_realtime_gen2.py",
        app_args=f"--init-time {init_time} --steps {steps}",
    )
    return (
        f"{directives}\n\n"
        f"{env}\n\n"
        f"REPO={repo}\n"
        f"CONFIG={config}\n"
        f"NGPUS={args.gpus}\n\n"
        f'echo "Realtime forecast - init: {init_time}  steps: {steps}"\n'
        f'echo "Config  : ${{CONFIG}}"\n'
        f"cd ${{REPO}}\n\n"
        f"{launch}\n"
    )


def _build_preprocess_slurm_script(
    args: argparse.Namespace,
    config: str,
    repo: str,
    save_loc: str = None,
) -> str:
    """Return a SLURM script that runs the preprocessing / scaler-fitting job."""
    job_name = getattr(args, "job_name", "credit_preprocess")
    directives = _slurm_directives(args, job_name, save_loc=save_loc)
    env = _slurm_env(args)
    torchrun = _slurm_torchrun(args)
    launch = _slurm_launch(args, torchrun, "credit/applications/preprocess.py")
    return (
        f"{directives}\n\n"
        f"{env}\n\n"
        f"REPO={repo}\n"
        f"CONFIG={config}\n"
        f"NGPUS={args.gpus}\n\n"
        f'echo "Preprocessing - scaler fitting"\n'
        f'echo "Config  : ${{CONFIG}}"\n'
        f"cd ${{REPO}}\n\n"
        f"{launch}\n"
    )


def _build_rollout_slurm_script(
    args: argparse.Namespace, config: str, repo: str, subset: int, n_subsets: int, save_loc: str = None
) -> str:
    """Return a SLURM script for one subset of an ensemble rollout."""
    job_name = f"{args.job_name[:10]}-{subset:02d}of{n_subsets:02d}"
    directives = _slurm_directives(args, job_name, save_loc=save_loc)
    env = _slurm_env(args)
    torchrun = _slurm_torchrun(args)
    launch = _slurm_launch(args, torchrun, "credit/applications/rollout_gen2.py")
    return (
        f"{directives}\n\n"
        f"{env}\n\n"
        f"REPO={repo}\n"
        f"CONFIG={config}\n"
        f"NGPUS={args.gpus}\n\n"
        f'echo "Ensemble rollout - subset {subset} of {n_subsets}"\n'
        f'echo "Config  : ${{CONFIG}}"\n'
        f"cd ${{REPO}}\n\n"
        f"{launch}\n"
    )


def _sbatch(script: str, save_loc: str | None = None) -> str:
    """Write *script*, call ``sbatch``, and return the numeric job ID string."""
    import datetime
    import subprocess
    import tempfile

    if save_loc:
        scripts_dir = os.path.join(os.path.expandvars(save_loc), "slurm_scripts")
        os.makedirs(scripts_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        script_path = os.path.join(scripts_dir, f"submit_{ts}.sh")
        with open(script_path, "w") as f:
            f.write(script)
        delete_after = False
    else:
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False)
        tmp.write(script)
        tmp.close()
        script_path = tmp.name
        delete_after = True

    try:
        result = subprocess.run(["sbatch", script_path], capture_output=True, text=True)
    finally:
        if delete_after:
            os.unlink(script_path)

    if result.returncode != 0:
        print(f"sbatch failed:\n{result.stderr}", file=sys.stderr)
        sys.exit(1)

    out = result.stdout.strip()
    # sbatch prints "Submitted batch job 123456"
    match = re.search(r"(\d+)", out)
    return match.group(1) if match else out


def _scheduler_ctx(args: argparse.Namespace) -> dict:
    """Return the loader/resolver/builder/submitter bundle for the chosen scheduler."""
    if getattr(args, "scheduler", "pbs") == "slurm":
        return {
            "name": "SLURM",
            "load": _load_slurm_config,
            "resolve": _resolve_slurm_opts,
            "submit": _sbatch,
            "build_train": _build_slurm_script,
            "build_realtime": _build_realtime_slurm_script,
            "build_preprocess": _build_preprocess_slurm_script,
            "build_rollout": _build_rollout_slurm_script,
        }
    return {
        "name": "PBS",
        "load": _load_pbs_config,
        "resolve": _resolve_pbs_opts,
        "submit": _qsub,
        "build_train": _build_pbs_script,
        "build_realtime": _build_realtime_pbs_script,
        "build_preprocess": _build_preprocess_pbs_script,
        "build_rollout": _build_rollout_pbs_script,
    }


def _derecho_nodes(args: argparse.Namespace) -> int:
    """Return the requested node count, defaulting to 1 when unset."""
    return int(getattr(args, "nodes", 1) or 1)


def _gpu_type_select(args: argparse.Namespace) -> str:
    """Return the ``:gpu_type=<x>`` fragment of a Casper ``select`` statement.

    Casper hosts a mix of GPUs (V100 / A100 / H100 / L40).  Omitting ``gpu_type``
    lets PBS schedule the job on *any* NVIDIA GPGPU, which usually queues much
    faster, so an unset (or ``any``/``none``) gpu_type drops the fragment
    entirely instead of pinning the job to one model.
    """
    gpu_type = getattr(args, "gpu_type", None)
    if not gpu_type or str(gpu_type).lower() in ("any", "none"):
        return ""
    return f":gpu_type={gpu_type}"


def _use_pbsdsh(args: argparse.Namespace) -> bool:
    """True when this job should launch via pbsdsh rather than mpiexec.

    pbsdsh only changes the *multi-node* path; single-node jobs always use
    ``torchrun --standalone`` regardless of ``--launcher``.
    """
    return _derecho_nodes(args) > 1 and (getattr(args, "launcher", "mpiexec") or "mpiexec") == "pbsdsh"


def _derecho_launch(args: argparse.Namespace, repo: str, app_relpath: str, app_args: str = "") -> str:
    """Return the derecho launch block for ``credit/applications/<app_relpath>``.

    One node → ``torchrun --standalone``; many nodes → ``mpiexec`` across
    ``nodes × gpus`` ranks with the head node's IP as the rendezvous master
    (``get_rank_info`` picks up rank/size from MPI in that case). Shared by every
    ``--mode``'s derecho builder so multi-node support stays uniform; the pbsdsh
    alternative is selected by the caller via :func:`_derecho_pbsdsh_script`.

    Expects the caller's header to define ``REPO`` and ``CONFIG``.
    """
    nodes = _derecho_nodes(args)
    app = f"${{REPO}}/credit/applications/{app_relpath}"
    extra = f" {app_args}" if app_args else ""
    torchrun = _resolve_torchrun(getattr(args, "conda_env", None))

    if nodes == 1:
        return textwrap.dedent(f"""\
            {torchrun} \\
                --standalone \\
                --nnodes=1 \\
                --nproc-per-node={args.gpus}{_torchrun_extra(args)} \\
                {app} -c ${{CONFIG}}{extra}
        """)

    cuda_devices = ",".join(str(i) for i in range(args.gpus))
    return textwrap.dedent(f"""\
        nodes_arr=( $( cat $PBS_NODEFILE ) )
        head_node="${{nodes_arr[0]}}"
        head_node_ip=$(ssh "${{head_node}}" hostname -i | awk '{{print $1}}')
        echo "Head node : ${{head_node_ip}}"
        MASTER_PORT=$(( RANDOM % 10000 + 20000 ))

        export CUDA_VISIBLE_DEVICES={cuda_devices}

        MASTER_ADDR=${{head_node_ip}} MASTER_PORT=${{MASTER_PORT}} \\
        mpiexec -n {nodes * args.gpus} --ppn {args.gpus} --cpu-bind none \\
            python {app} -c ${{CONFIG}}{extra}
    """)


def _derecho_pbsdsh_script(
    args: argparse.Namespace,
    config: str,
    repo: str,
    app_relpath: str,
    output_line: str,
    depend_line: str,
    save_loc: str = None,
    app_args: str = "",
) -> str:
    """Return a full derecho PBS script launching *app_relpath* via pbsdsh + torchrun.

    Multi-node alternative to the mpiexec launch, selected by ``credit submit --launcher
    pbsdsh``. One pbsdsh task per node, each running ``torchrun --nproc-per-node``; NCCL
    runs over the libfabric module. The launch logic and its rationale live in
    :func:`credit.pbs._pbsdsh_launch_block`, shared with the standalone launcher in
    ``credit/pbs.py`` so the two stay in lockstep.

    ``app_args`` carries entrypoint-specific flags (e.g. realtime's ``--init-time`` /
    ``--steps``) appended after ``-c <config>``. ``torchrun_args`` is appended to the
    torchrun invocation; the per-node script is written through an unquoted heredoc, so
    any ``$`` in it expands on the mother-superior node when that script is written.
    """
    logs_dir = os.path.join(os.path.expandvars(save_loc), "logs") if save_loc else "."
    conda_env = args.conda_env
    torchrun = _resolve_torchrun(conda_env)

    header = textwrap.dedent(f"""\
        #!/bin/bash -l
        #PBS -A {args.account}
        #PBS -N {args.job_name}
        #PBS -l walltime={args.walltime}
        #PBS -l select={args.nodes}:ncpus={args.cpus}:ngpus={args.gpus}:mem={args.mem}
        #PBS -q {args.queue}
        #PBS -j oe
        #PBS -k eod
        #PBS -r n
        {output_line}
        {depend_line}
        module --force purge
        module load {PBSDSH_DERECHO_MODULES}

        conda activate {args.conda_env}
        {DERECHO_MPICH_GTL_FIX}

        echo "Nodes     : {args.nodes}"
        echo "GPUs/node : {args.gpus}"
        echo "Config    : {config}"
    """)
    block = _pbsdsh_launch_block(
        torchrun=torchrun + _torchrun_extra(args),
        script_path=f"{repo}/credit/applications/{app_relpath}",
        config_path=config,
        num_gpus=args.gpus,
        logdir_parent=logs_dir,
        app_args=app_args,
    )
    return header + block


def _build_pbs_script(
    args: argparse.Namespace,
    config: str,
    repo: str,
    account: str = None,
    depend_on: str = None,
    save_loc: str = None,
) -> str:
    """Return a PBS batch script string for the given args and config path."""
    if save_loc:
        logs_dir = os.path.join(os.path.expandvars(save_loc), "logs")
        os.makedirs(logs_dir, exist_ok=True)
        output_line = f"#PBS -o {logs_dir}"
    else:
        output_line = ""

    is_casper = getattr(args, "cluster", "casper") == "casper"
    d = _PBS_DEFAULTS["casper" if is_casper else "derecho"]
    _d = argparse.Namespace(torchrun=None, conda_env=None, **d)
    args = argparse.Namespace(**{**vars(_d), **{k: v for k, v in vars(args).items() if v is not None}})
    if account is not None:
        args.account = account
    depend_line = f"#PBS -W depend=afterok:{depend_on}\n" if depend_on else ""

    if args.cluster == "casper":
        return textwrap.dedent(f"""\
            #!/bin/bash -l
            #PBS -N {args.job_name}
            #PBS -l select=1:ncpus={args.cpus}:ngpus={args.gpus}:mem={args.mem}{_gpu_type_select(args)}
            #PBS -l walltime={args.walltime}
            #PBS -A {args.account}
            #PBS -q {args.queue}
            #PBS -j oe
            #PBS -k eod
            {output_line}
            {depend_line}
            module load conda/latest

            conda activate {args.conda_env}

            REPO={repo}
            CONFIG={config}
            NGPUS={args.gpus}
            TORCHRUN={getattr(args, "torchrun", None) or "$(which torchrun)"}

            echo "Config : ${{CONFIG}}"
            echo "Node   : $(hostname)"
            echo "GPUs   : ${{NGPUS}}"
            echo "torchrun: ${{TORCHRUN}}"

            ${{TORCHRUN}} --standalone --nnodes=1 --nproc-per-node=${{NGPUS}}{_torchrun_extra(args)} \\
                ${{REPO}}/credit/applications/train_gen2.py -c ${{CONFIG}}
        """)

    else:  # derecho
        nodes = _derecho_nodes(args)
        if _use_pbsdsh(args):
            return _derecho_pbsdsh_script(args, config, repo, "train_gen2.py", output_line, depend_line, save_loc)
        header = textwrap.dedent(f"""\
            #!/bin/bash
            #PBS -A {args.account}
            #PBS -N {args.job_name}
            #PBS -l walltime={args.walltime}
            #PBS -l select={nodes}:ncpus={args.cpus}:ngpus={args.gpus}:mem={args.mem}
            #PBS -q {args.queue}
            #PBS -j oe
            #PBS -k eod
            #PBS -r n
            {output_line}
            {depend_line}
            module load ncarenv/24.12 gcc/12.4.0 ncarcompilers craype cray-mpich/8.1.29 \\
                        cuda/12.3.2 conda/latest cudnn/9.2.0.82-12 mkl/2025.0.1

            conda activate {args.conda_env}
            {DERECHO_MPICH_GTL_FIX}

            REPO={repo}
            CONFIG={config}

            total_gpus=$(( {nodes} * {args.gpus} ))
            echo "Nodes     : {nodes}"
            echo "GPUs/node : {args.gpus}"
            echo "Total GPUs: ${{total_gpus}}"
            echo "Config    : ${{CONFIG}}"
            cd ${{REPO}}
        """)

        return header + _derecho_launch(args, repo, "train_gen2.py")


def _snapshot_config(config: str, mode: str) -> str:
    """Write the config a job will run from to ``<save_loc>/job_configs/`` and return its absolute path.

    The job reads this copy, with relative paths made absolute, so it runs exactly what was submitted.
    """
    ts = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    return _write_job_config(config, os.path.join("job_configs", f"config_{mode}_{ts}.yml"))


def _qsub(script: str, save_loc: str | None = None) -> str:
    """Write *script* to save_loc/pbs_scripts/, call qsub, and return the job ID string."""
    import datetime
    import subprocess
    import tempfile

    if save_loc:
        scripts_dir = os.path.join(os.path.expandvars(save_loc), "pbs_scripts")
        os.makedirs(scripts_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        script_path = os.path.join(scripts_dir, f"submit_{ts}.sh")
        with open(script_path, "w") as f:
            f.write(script)
        delete_after = False
    else:
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".sh", delete=False)
        tmp.write(script)
        tmp.close()
        script_path = tmp.name
        delete_after = True

    try:
        result = subprocess.run(["qsub", script_path], capture_output=True, text=True)
    finally:
        if delete_after:
            os.unlink(script_path)

    if result.returncode != 0:
        print(f"qsub failed:\n{result.stderr}", file=sys.stderr)
        sys.exit(1)

    return result.stdout.strip()


def _print_submitted(job_ids: list, cluster: str, scheduler: str, config: str, save_loc: str) -> None:
    """Print a confirmation of the submitted job number(s), the config, and the log directory.

    qsub returns ``<number>.<server>`` (e.g. ``5875448.casper-pbs``); only the
    number is shown.  The log directory matches the one the batch scripts write to.
    """
    numbers = [str(job_id).split(".", 1)[0] for job_id in job_ids]
    jobs = f"Job {numbers[0]}" if len(numbers) == 1 else f"Jobs {', '.join(numbers)}"
    print(f"[SUCCESS] {jobs} submitted to {cluster.capitalize()} ({scheduler}).")
    print(f"  Config: {config}")
    print(f"  Logs:   {os.path.join(save_loc, 'logs')}", flush=True)


def _compute_chain(args: argparse.Namespace) -> int:
    """Return the number of jobs to chain."""
    if args.chain is not None:
        return args.chain
    try:
        with open(args.config) as f:
            conf = yaml.safe_load(f)
        trainer = conf.get("trainer", {})
        epochs = int(trainer["epochs"])
        num_epoch = int(trainer["num_epoch"])
        return math.ceil(epochs / num_epoch)
    except Exception:
        return 1


def _account_label(args: argparse.Namespace) -> str:
    """Return the account line for the job plan; a SLURM job with none charges the default allocation."""
    account = getattr(args, "account", None)
    if account:
        return account
    if getattr(args, "scheduler", "pbs") == "slurm":
        return "(none; SLURM charges your default allocation)"
    return _UNSET_ACCOUNT


def _print_job_plan(args: argparse.Namespace, n_jobs: int) -> None:
    """Print a human-readable summary of what is about to be submitted."""
    from credit.trainers.preflight import estimate_dataloader_memory_gib

    try:
        with open(args.config) as f:
            conf = yaml.safe_load(f)
    except Exception:
        conf = {}

    trainer = conf.get("trainer", {})
    epochs = trainer.get("epochs", "?")
    per_job = trainer.get("num_epoch", "?")

    gpu_str = f"{args.gpus} GPU(s)"
    if args.cluster == "derecho" and args.nodes > 1:
        gpu_str = f"{args.gpus} GPU(s) × {args.nodes} nodes ({args.gpus * args.nodes} total)"

    mem_est = estimate_dataloader_memory_gib(conf)
    mem_str = f"~{mem_est:.0f} GiB" if mem_est > 0 else "unknown"
    mem_warn = "  ⚠  consider reducing thread_workers / prefetch_factor" if mem_est > 24 else ""

    chain_desc = f"{n_jobs} job(s)  ({epochs} epochs ÷ {per_job} per job)" if n_jobs > 1 else "1 job (no chaining)"

    sep = "=" * 52
    logger.info(
        "\n%s\n  Job plan\n%s\n"
        "  Cluster  : %s\n"
        "  Account  : %s\n"
        "  Config   : %s\n"
        "  GPUs     : %s\n"
        "  Memory   : %s per node\n"
        "  Walltime : %s per job\n"
        "  Chain    : %s\n"
        "  DataLoader memory est. : %s%s\n"
        "%s",
        sep,
        sep,
        args.cluster,
        _account_label(args),
        getattr(args, "config", "unset"),
        gpu_str,
        getattr(args, "mem", None) or "site default",
        args.walltime,
        chain_desc,
        mem_str,
        mem_warn,
        sep,
    )


def _build_realtime_pbs_script(
    args: argparse.Namespace,
    config: str,
    repo: str,
    init_time: str,
    steps: int,
    save_loc: str = None,
) -> str:
    """Return a PBS script that runs a single realtime forecast."""
    if save_loc:
        logs_dir = os.path.join(os.path.expandvars(save_loc), "logs")
        os.makedirs(logs_dir, exist_ok=True)
        output_line = f"#PBS -o {logs_dir}"
    else:
        output_line = ""

    job_name = getattr(args, "job_name", "credit_realtime")

    if args.cluster == "casper":
        return textwrap.dedent(f"""\
            #!/bin/bash -l
            #PBS -N {job_name}
            #PBS -l select=1:ncpus={args.cpus}:ngpus={args.gpus}:mem={args.mem}{_gpu_type_select(args)}
            #PBS -l walltime={args.walltime}
            #PBS -A {args.account}
            #PBS -q {args.queue}
            #PBS -j oe
            #PBS -k eod
            {output_line}

            module load conda/latest

            conda activate {args.conda_env}

            REPO={repo}
            CONFIG={config}
            NGPUS={args.gpus}
            TORCHRUN={getattr(args, "torchrun", None) or "$(which torchrun)"}

            echo "Realtime forecast — init: {init_time}  steps: {steps}"
            echo "Config  : ${{CONFIG}}"
            echo "Node    : $(hostname)"

            ${{TORCHRUN}} --standalone --nnodes=1 --nproc-per-node=${{NGPUS}}{_torchrun_extra(args)} \\
                ${{REPO}}/credit/applications/rollout_realtime_gen2.py \\
                -c ${{CONFIG}} --init-time {init_time} --steps {steps}
        """)

    else:  # derecho
        nodes = _derecho_nodes(args)
        app_args = f"--init-time {init_time} --steps {steps}"
        if _use_pbsdsh(args):
            args = copy.copy(args)
            args.job_name = job_name
            return _derecho_pbsdsh_script(
                args, config, repo, "rollout_realtime_gen2.py", output_line, "", save_loc, app_args=app_args
            )
        header = textwrap.dedent(f"""\
            #!/bin/bash
            #PBS -A {args.account}
            #PBS -N {job_name}
            #PBS -l walltime={args.walltime}
            #PBS -l select={nodes}:ncpus={args.cpus}:ngpus={args.gpus}:mem={args.mem}
            #PBS -q {args.queue}
            #PBS -j oe
            #PBS -k eod
            #PBS -r n
            {output_line}

            module load ncarenv/24.12 gcc/12.4.0 ncarcompilers craype cray-mpich/8.1.29 \\
                        cuda/12.3.2 conda/latest

            conda activate {args.conda_env}
            {DERECHO_MPICH_GTL_FIX}

            REPO={repo}
            CONFIG={config}

            echo "Realtime forecast — init: {init_time}  steps: {steps}"
            echo "Config    : ${{CONFIG}}"
            echo "Nodes     : {nodes}  GPUs/node: {args.gpus}"
        """)
        return header + _derecho_launch(args, repo, "rollout_realtime_gen2.py", app_args=app_args)


def _build_preprocess_pbs_script(
    args: argparse.Namespace,
    config: str,
    repo: str,
    save_loc: str = None,
) -> str:
    """Return a PBS script that runs the preprocessing / scaler-fitting job."""
    if save_loc:
        logs_dir = os.path.join(os.path.expandvars(save_loc), "logs")
        os.makedirs(logs_dir, exist_ok=True)
        output_line = f"#PBS -o {logs_dir}"
    else:
        output_line = ""

    job_name = getattr(args, "job_name", "credit_preprocess")

    if args.cluster == "casper":
        return textwrap.dedent(f"""\
            #!/bin/bash -l
            #PBS -N {job_name}
            #PBS -l select=1:ncpus={args.cpus}:ngpus={args.gpus}:mem={args.mem}{_gpu_type_select(args)}
            #PBS -l walltime={args.walltime}
            #PBS -A {args.account}
            #PBS -q {args.queue}
            #PBS -j oe
            #PBS -k eod
            {output_line}

            module load conda/latest

            conda activate {args.conda_env}

            REPO={repo}
            CONFIG={config}
            NGPUS={args.gpus}
            TORCHRUN={getattr(args, "torchrun", None) or "$(which torchrun)"}

            echo "Preprocessing — scaler fitting"
            echo "Config  : ${{CONFIG}}"
            echo "Node    : $(hostname)"
            echo "GPUs    : ${{NGPUS}}"

            ${{TORCHRUN}} --standalone --nnodes=1 --nproc-per-node=${{NGPUS}}{_torchrun_extra(args)} \\
                ${{REPO}}/credit/applications/preprocess.py -c ${{CONFIG}}
        """)

    else:  # derecho
        nodes = _derecho_nodes(args)
        if _use_pbsdsh(args):
            # Preprocess has no chaining, so no depend line.
            args = copy.copy(args)
            args.job_name = job_name
            return _derecho_pbsdsh_script(args, config, repo, "preprocess.py", output_line, "", save_loc)
        header = textwrap.dedent(f"""\
            #!/bin/bash
            #PBS -A {args.account}
            #PBS -N {job_name}
            #PBS -l walltime={args.walltime}
            #PBS -l select={nodes}:ncpus={args.cpus}:ngpus={args.gpus}:mem={args.mem}
            #PBS -q {args.queue}
            #PBS -j oe
            #PBS -k eod
            #PBS -r n
            {output_line}

            module load ncarenv/24.12 gcc/12.4.0 ncarcompilers craype cray-mpich/8.1.29 \\
                        cuda/12.3.2 conda/latest

            conda activate {args.conda_env}
            {DERECHO_MPICH_GTL_FIX}

            REPO={repo}
            CONFIG={config}

            echo "Preprocessing — scaler fitting"
            echo "Config    : ${{CONFIG}}"
            echo "Nodes     : {nodes}  GPUs/node: {args.gpus}"
        """)
        return header + _derecho_launch(args, repo, "preprocess.py")


def _do_submit_preprocess(args: argparse.Namespace) -> None:
    """Submit a single job for preprocessing / scaler fitting."""
    repo = _repo_root()
    ctx = _scheduler_ctx(args)
    sched_cfg = ctx["load"](args.config)

    if not hasattr(args, "nodes"):
        args.nodes = None
    if not hasattr(args, "torchrun"):
        args.torchrun = None

    args = ctx["resolve"](args, sched_cfg)

    with open(args.config) as f:
        conf = yaml.safe_load(f)
    save_loc = resolve_path(conf.get("save_loc", "."), args.config)
    config_abs = _snapshot_config(args.config, "preprocess")

    sep = "=" * 52
    logger.info(
        "\n%s\n  Preprocess job plan\n%s\n"
        "  Scheduler : %s\n"
        "  Cluster   : %s\n"
        "  Account   : %s\n"
        "  Config    : %s\n"
        "  Nodes     : %s\n"
        "  GPUs      : %s per node  (%s total)\n"
        "  Memory    : %s per node\n"
        "  Walltime  : %s\n"
        "%s",
        sep,
        sep,
        ctx["name"],
        args.cluster,
        args.account,
        args.config,
        args.nodes,
        args.gpus,
        args.nodes * args.gpus,
        getattr(args, "mem", None) or "site default",
        args.walltime,
        sep,
    )

    script = ctx["build_preprocess"](args, config_abs, repo, save_loc=save_loc)

    if args.dry_run:
        print(script)
        return

    job_id = ctx["submit"](script, save_loc=save_loc)
    logger.info("Submitted: %s", job_id)
    _print_submitted([job_id], args.cluster, ctx["name"], config_abs, save_loc)


def _do_submit_realtime(args: argparse.Namespace) -> None:
    """Submit a single job for a realtime forecast."""
    repo = _repo_root()
    ctx = _scheduler_ctx(args)
    sched_cfg = ctx["load"](args.config)

    if not hasattr(args, "nodes"):
        args.nodes = None
    if not hasattr(args, "torchrun"):
        args.torchrun = None

    args = ctx["resolve"](args, sched_cfg)

    with open(args.config) as f:
        conf = yaml.safe_load(f)
    save_loc = resolve_path(conf.get("save_loc", "."), args.config)
    config_abs = _snapshot_config(args.config, "realtime")

    init_time = args.init_time
    steps = getattr(args, "steps", 40)

    sep = "=" * 52
    logger.info(
        "\n%s\n  Realtime job plan\n%s\n"
        "  Scheduler : %s\n"
        "  Cluster   : %s\n"
        "  Account   : %s\n"
        "  Config    : %s\n"
        "  Init time : %s\n"
        "  Steps     : %s\n"
        "  Nodes     : %s\n"
        "  GPUs      : %s per node  (%s total)\n"
        "  Walltime  : %s\n"
        "%s",
        sep,
        sep,
        ctx["name"],
        args.cluster,
        args.account,
        args.config,
        init_time,
        steps,
        args.nodes,
        args.gpus,
        args.nodes * args.gpus,
        args.walltime,
        sep,
    )

    script = ctx["build_realtime"](args, config_abs, repo, init_time, steps, save_loc=save_loc)

    if args.dry_run:
        print(script)
        return

    job_id = ctx["submit"](script, save_loc=save_loc)
    logger.info("Submitted: %s", job_id)
    _print_submitted([job_id], args.cluster, ctx["name"], config_abs, save_loc)


def _submit(args: argparse.Namespace) -> None:
    """Generate and optionally submit PBS batch scripts, with optional chaining."""
    args.config = os.path.abspath(args.config)  # so errors report a full path
    mode = getattr(args, "submit_mode", "train")
    if mode == "preprocess":
        _do_submit_preprocess(args)
        return
    if mode == "rollout":
        _do_submit_rollout(args)
        return
    if mode == "realtime":
        _do_submit_realtime(args)
        return

    repo = _repo_root()
    ctx = _scheduler_ctx(args)
    sched_cfg = ctx["load"](args.config)
    args = ctx["resolve"](args, sched_cfg)
    build = ctx["build_train"]
    submit = ctx["submit"]
    with open(args.config) as f:
        _full_conf = yaml.safe_load(f)
    save_loc = resolve_path(_full_conf.get("save_loc", "."), args.config)
    n_jobs = _compute_chain(args)

    _print_job_plan(args, n_jobs)

    if args.reload:
        first_config = _write_reload_config(args.config)
        logger.info("Reload config written: %s", first_config)
    else:
        first_config = _snapshot_config(args.config, "train")

    reload_config = _write_reload_config(os.path.abspath(args.config)) if n_jobs > 1 else None

    if args.dry_run:
        script = build(args, first_config, repo, depend_on=None, save_loc=save_loc)
        print(f"# --- Job 1/{n_jobs} ---")
        print(script)
        if n_jobs > 1:
            script2 = build(args, reload_config, repo, depend_on="<job_1_id>", save_loc=save_loc)
            print(f"# --- Jobs 2..{n_jobs}/{n_jobs} (afterok chained, reload config) ---")
            print(script2)
        return

    script = build(args, first_config, repo, depend_on=None, save_loc=save_loc)
    job_id = submit(script, save_loc=save_loc)
    logger.info("[1/%d] %s  %s", n_jobs, job_id, first_config)
    job_ids = [job_id]

    for i in range(2, n_jobs + 1):
        script = build(args, reload_config, repo, depend_on=job_id, save_loc=save_loc)
        job_id = submit(script, save_loc=save_loc)
        logger.info("[%d/%d] %s  afterok  (reload)", i, n_jobs, job_id)
        job_ids.append(job_id)

    _print_submitted(job_ids, args.cluster, ctx["name"], first_config, save_loc)


def _build_rollout_pbs_script(
    args: argparse.Namespace, config: str, repo: str, subset: int, n_subsets: int, save_loc: str = None
) -> str:
    """Return a PBS script for one subset of an ensemble rollout."""
    job_name = f"{args.job_name[:10]}-{subset:02d}of{n_subsets:02d}"
    if save_loc:
        logs_dir = os.path.join(os.path.expandvars(save_loc), "logs")
        os.makedirs(logs_dir, exist_ok=True)
        output_line = f"#PBS -o {logs_dir}"
    else:
        output_line = ""

    if args.cluster == "casper":
        torchrun = args.torchrun or _resolve_torchrun(args.conda_env)
        return textwrap.dedent(f"""\
            #!/bin/bash -l
            #PBS -N {job_name}
            #PBS -l select=1:ncpus={args.cpus}:ngpus={args.gpus}:mem={args.mem}{_gpu_type_select(args)}
            #PBS -l walltime={args.walltime}
            #PBS -A {args.account}
            #PBS -q {args.queue}
            #PBS -j oe
            #PBS -k eod
            {output_line}

            module load conda/latest

            conda activate {args.conda_env}

            REPO={repo}
            CONFIG={config}
            NGPUS={args.gpus}

            echo "Ensemble rollout — subset {subset} of {n_subsets}"
            echo "Config  : ${{CONFIG}}"
            echo "Node    : $(hostname)"
            echo "GPUs    : ${{NGPUS}}"

            {torchrun} --standalone --nnodes=1 --nproc-per-node=${{NGPUS}}{_torchrun_extra(args)} \\
                ${{REPO}}/credit/applications/rollout_gen2.py \\
                -c ${{CONFIG}}
                # -c ${{CONFIG}} --subset {subset} --no_subset {n_subsets}  # rollout_gen2.py does not support these flags yet
        """)

    else:  # derecho
        nodes = _derecho_nodes(args)
        if _use_pbsdsh(args):
            # Rollout jobs are submitted in parallel, never chained, so no depend line.
            args = copy.copy(args)
            args.job_name = job_name
            return _derecho_pbsdsh_script(args, config, repo, "rollout_gen2.py", output_line, "", save_loc)
        header = textwrap.dedent(f"""\
            #!/bin/bash
            #PBS -A {args.account}
            #PBS -N {job_name}
            #PBS -l walltime={args.walltime}
            #PBS -l select={nodes}:ncpus={args.cpus}:ngpus={args.gpus}:mem={args.mem}
            #PBS -q {args.queue}
            #PBS -j oe
            #PBS -k eod
            #PBS -r n
            {output_line}

            module load ncarenv/24.12 gcc/12.4.0 ncarcompilers craype cray-mpich/8.1.29 \\
                        cuda/12.3.2 conda/latest

            conda activate {args.conda_env}
            {DERECHO_MPICH_GTL_FIX}

            REPO={repo}
            CONFIG={config}

            echo "Ensemble rollout — subset {subset} of {n_subsets}"
            echo "Config    : ${{CONFIG}}"
            echo "Nodes     : {nodes}  GPUs/node: {args.gpus}"
        """)
        return (
            header
            + _derecho_launch(args, repo, "rollout_gen2.py")
            + f"    # -c ${{CONFIG}} --subset {subset} --no_subset {n_subsets}"
            "  # rollout_gen2.py does not support these flags yet\n"
        )


def _print_ensemble_rollout_plan(args: argparse.Namespace, n_jobs: int, n_forecasts, ensemble_size) -> None:
    """Print a human-readable summary of an ensemble rollout submission."""
    if isinstance(n_forecasts, int):
        per_job = -(-n_forecasts // n_jobs)  # ceiling division
        total_runs = n_forecasts * ensemble_size if isinstance(ensemble_size, int) else "?"
    else:
        per_job = "?"
        total_runs = "?"

    sep = "=" * 56
    logger.info(
        "\n%s\n  Ensemble rollout plan\n%s\n"
        "  Cluster        : %s\n"
        "  Account        : %s\n"
        "  Config         : %s\n"
        "  Init times     : %s  (%s per job)\n"
        "  Ensemble size  : %s  →  %s total forecasts\n"
        "  Parallel jobs  : %s  (all start at once, no dependencies)\n"
        "  Nodes per job  : %s\n"
        "  GPUs per job   : %s per node  (%s total)\n"
        "  Walltime/job   : %s\n"
        "%s",
        sep,
        sep,
        args.cluster,
        args.account,
        args.config,
        n_forecasts,
        per_job,
        ensemble_size,
        total_runs,
        n_jobs,
        args.nodes,
        args.gpus,
        args.nodes * args.gpus,
        args.walltime,
        sep,
    )


def _rollout_ensemble(args: argparse.Namespace) -> None:
    """Deprecated: use ``credit submit --mode rollout`` instead."""
    print(
        "WARNING: credit rollout-ensemble is deprecated.\n"
        "Use instead:\n"
        "  credit submit --cluster <casper|derecho> --mode rollout --jobs N -c config.yml\n",
        file=sys.stderr,
    )
    args.submit_mode = "rollout"
    if not hasattr(args, "reload"):
        args.reload = False
    if not hasattr(args, "chain"):
        args.chain = None
    if not hasattr(args, "nodes"):
        args.nodes = None
    _submit(args)


def _do_submit_rollout(args: argparse.Namespace) -> None:
    """Submit N parallel rollout jobs to cover all init times."""
    repo = _repo_root()
    ctx = _scheduler_ctx(args)
    sched_cfg = ctx["load"](args.config)

    is_casper = args.cluster == "casper"
    _rollout_defaults = {
        "ngpus": 1,
        "ncpus": 8 if is_casper else 16,
        "mem": "128GB",
        "walltime": "06:00:00",
    }
    # pbs.mem: auto is sized for training; a rollout keeps its own default.
    merged_cfg = {
        **_rollout_defaults,
        **{k: v for k, v in sched_cfg.items() if v is not None and not (k == "mem" and _is_auto(v))},
    }

    if not hasattr(args, "nodes"):
        args.nodes = None
    if not hasattr(args, "torchrun"):
        args.torchrun = None

    args = ctx["resolve"](args, merged_cfg)

    n_jobs = args.jobs

    conf = {}
    try:
        with open(args.config) as f:
            conf = yaml.safe_load(f)

        if "inference" in conf:
            inf_conf = conf["inference"]
            if inf_conf.get("run_mode", "batch") == "single":
                n_forecasts = 1
            else:
                from credit.trainers.rollout_utils import batch_init_times

                n_forecasts = len(batch_init_times(inf_conf["batch_forecast"]))
            ensemble_size = inf_conf.get("ensemble_size", 1)
        else:
            from credit.forecast import load_forecasts

            n_forecasts = len(load_forecasts(conf))
            ensemble_size = conf.get("predict", {}).get("ensemble_size", 1)
    except Exception:
        n_forecasts = "?"
        ensemble_size = "?"

    _print_ensemble_rollout_plan(args, n_jobs, n_forecasts, ensemble_size)

    config_abs = _snapshot_config(args.config, "rollout")
    rollout_save_loc = resolve_path(conf.get("save_loc", "."), args.config)

    if args.dry_run:
        for i in range(1, n_jobs + 1):
            print(f"# {'=' * 50}")
            print(f"# Job {i}/{n_jobs}  (subset {i} of {n_jobs})")
            print(f"# {'=' * 50}")
            print(ctx["build_rollout"](args, config_abs, repo, i, n_jobs, save_loc=rollout_save_loc))
        return

    job_ids = []
    for i in range(1, n_jobs + 1):
        script = ctx["build_rollout"](args, config_abs, repo, i, n_jobs, save_loc=rollout_save_loc)
        job_id = ctx["submit"](script, save_loc=rollout_save_loc)
        job_ids.append(job_id)
        logger.info("[%2d/%d] %s", i, n_jobs, job_id)

    save_forecast = conf.get("inference", {}).get("save_forecast") or conf.get("predict", {}).get("save_forecast")
    save_forecast = resolve_path(save_forecast, args.config) if save_forecast else "<save_forecast in config>"
    monitor = "squeue -u $USER" if ctx["name"] == "SLURM" else "qstat -u $USER"
    logger.info(
        "\nSubmitted %d parallel rollout jobs.\nOutput will be written to: %s\nMonitor with:\n  %s",
        n_jobs,
        save_forecast,
        monitor,
    )
    _print_submitted(job_ids, args.cluster, ctx["name"], config_abs, rollout_save_loc)

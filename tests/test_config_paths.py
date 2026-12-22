"""Relative paths in a config resolve against the config file's directory, not the current working directory.

Most tests write CONFIG to ``tmp_path/cfg/config.yml`` and run from ``tmp_path/elsewhere``.
"""

import glob
import os
import subprocess
import sys

import pytest
import yaml

import credit.cli as cli
from credit.config_paths import resolve_config_paths

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Every path is relative. epochs / num_epoch = 2, so `credit submit` chains two training jobs.
# Deliberately incomplete: the train_gen2 and rollout_gen2 tests rely on validation errors to stop early.
CONFIG = """\
save_loc: ./run
data: {source: {ERA5: {}}, forecast_len: 1, valid_forecast_len: 1, timestep: 6h}
trainer: {type: era5-gen2, epochs: 10, num_epoch: 5}
preblocks:
  per_step:
    scaler: {type: bridgescaler_transform, args: {scaler_path: s.json}}
loss: {type: base, args: {training_loss: mse, scaler_path: ./run/s.json}}
inference: {save_forecast: ./run/rollout, run_mode: single}
pbs: {project: TEST0000, job_name: t, conda: /some/env}
"""


def test_resolve_config_paths(tmp_path, monkeypatch):
    conf = yaml.safe_load(CONFIG)
    cfg = tmp_path / "cfg"
    resolve_config_paths(conf, str(cfg / "config.yml"))
    assert conf["save_loc"] == str(cfg / "run")
    assert conf["preblocks"]["per_step"]["scaler"]["args"]["scaler_path"] == str(cfg / "s.json")
    assert conf["loss"]["args"]["scaler_path"] == str(cfg / "run" / "s.json")
    assert conf["inference"]["save_forecast"] == str(cfg / "run" / "rollout")

    # $VAR and ~ paths that expand to absolute paths are left exactly as written.
    monkeypatch.setenv("CREDIT_TEST_ROOT", "/scratch/me")
    conf = {"save_loc": "$CREDIT_TEST_ROOT/run", "inference": {"save_forecast": "~/out"}}
    assert resolve_config_paths(conf, str(cfg / "config.yml")) == []
    assert conf == {"save_loc": "$CREDIT_TEST_ROOT/run", "inference": {"save_forecast": "~/out"}}


def test_submit_train_dry_run_from_another_directory(tmp_path):
    """End to end: the real `credit` command, run from a directory other than the config's."""
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "config.yml").write_text(CONFIG)
    (tmp_path / "elsewhere").mkdir()
    run = tmp_path / "cfg" / "run"

    result = subprocess.run(
        [sys.executable, "-m", "credit.cli", "submit", "--cluster", "derecho", "-c", "../cfg/config.yml", "--dry-run"],
        cwd=tmp_path / "elsewhere",
        env={**os.environ, "PYTHONPATH": REPO},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    lines = result.stdout.splitlines()

    # Both chained jobs log to <config dir>/run, not <cwd>/run.
    assert [ln for ln in lines if ln.startswith("#PBS -o")] == [f"#PBS -o {run / 'logs'}"] * 2
    # Job 1 runs from the run directory's config snapshot, jobs 2+ from its reload config (written at submit).
    job1_config, job2_config = [ln.removeprefix("CONFIG=") for ln in lines if ln.startswith("CONFIG=")]
    run_dir = os.path.dirname(job1_config)
    assert os.path.dirname(run_dir) == str(run / ".credit" / "runs")
    assert os.path.basename(job1_config) == "config.yml"
    assert job2_config == os.path.join(run_dir, "config_reload.yml")
    assert os.listdir(tmp_path / "elsewhere") == []


def test_submit_train_snapshots_absolute_paths(tmp_path, monkeypatch):
    """The run's config snapshot and reload config do not live next to the config, so they hold absolute paths."""
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "config.yml").write_text(CONFIG)
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    run = tmp_path / "cfg" / "run"

    scripts = []

    def fake_qsub(script, save_loc=None):
        scripts.append(script)
        return f"{len(scripts)}.pbs"

    monkeypatch.setattr(sys.modules["credit.cli._submit"], "_qsub", fake_qsub)
    monkeypatch.setattr(sys, "argv", ["credit", "submit", "--cluster", "derecho", "-c", "../cfg/config.yml"])
    cli.main()

    configs = [ln.removeprefix("CONFIG=") for s in scripts for ln in s.splitlines() if ln.startswith("CONFIG=")]
    assert [os.path.basename(path) for path in configs] == ["config.yml", "config_reload.yml"]
    for path in configs:
        conf = yaml.safe_load(open(path))
        assert conf["save_loc"] == str(run)
        assert conf["loss"]["args"]["scaler_path"] == str(run / "s.json")
    assert os.listdir(tmp_path / "elsewhere") == []


def test_submit_other_modes_dry_run_from_another_directory(tmp_path, monkeypatch, capsys):
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "config.yml").write_text(CONFIG)
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    run = tmp_path / "cfg" / "run"

    for mode_args in [["preprocess"], ["rollout", "--jobs", "2"], ["realtime", "--init-time", "2024-01-15T00"]]:
        argv = ["credit", "submit", "--cluster", "casper", "-c", "../cfg/config.yml", "--mode", *mode_args, "--dry-run"]
        monkeypatch.setattr(sys, "argv", argv)
        cli.main()

        lines = capsys.readouterr().out.splitlines()
        assert {ln for ln in lines if ln.startswith("#PBS -o")} == {f"#PBS -o {run / 'logs'}"}
        (config,) = {ln.removeprefix("CONFIG=") for ln in lines if ln.startswith("CONFIG=")}
        assert os.path.dirname(os.path.dirname(config)) == str(run / ".credit" / "runs")
        assert os.path.basename(config) == "config.yml"
    assert os.listdir(tmp_path / "elsewhere") == []


def test_check_warns_about_relative_paths_and_checks_the_resolved_location(tmp_path):
    cfg = tmp_path / "cfg"
    rep = cli._Report("config.yml")
    cli._run_checks(yaml.safe_load(CONFIG), rep, config_path=str(cfg / "config.yml"))

    warned = {f.where: f.message for f in rep.findings if "Relative path" in f.message}
    assert str(cfg / "run") in warned["save_loc"]
    # The "scaler not found" note names the resolved path, i.e. where the job will look for it.
    assert any(str(cfg / "run" / "s.json") in f.message for f in rep.findings if f.severity == "info")


def test_train_gen2_resolves_save_loc_against_config(tmp_path, monkeypatch):
    from credit.applications import train_gen2

    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "config.yml").write_text(CONFIG)
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")

    monkeypatch.setattr(sys, "argv", ["train_gen2.py", "-c", "../cfg/config.yml"])
    # CONFIG has no trainer.parallelism, so main_cli() fails that check and stops there. Reaching that error means
    # everything before it ran, including resolving save_loc and writing <save_loc>/model.yml (checked below).
    with pytest.raises(AssertionError, match="trainer.parallelism"):
        train_gen2.main_cli()

    assert (tmp_path / "cfg" / "run" / "model.yml").is_file()
    assert os.listdir(tmp_path / "elsewhere") == []


def test_rollout_gen2_resolves_save_forecast_against_config(tmp_path, monkeypatch):
    from credit.applications import rollout_gen2

    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "config.yml").write_text(CONFIG)
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")

    monkeypatch.setattr(sys, "argv", ["rollout_gen2.py", "-c", "../cfg/config.yml"])
    # CONFIG has no single_forecast.start_datetime, so main() fails that check and stops there. Reaching that error
    # means everything before it ran, including resolving save_forecast and creating that directory (checked below).
    with pytest.raises(AssertionError, match="start_datetime"):
        rollout_gen2.main()
    assert (tmp_path / "cfg" / "run" / "rollout").is_dir()
    assert os.listdir(tmp_path / "elsewhere") == []

    # A --save-dir typed on the command line is relative to the cwd, like any other CLI path. Same stopping point.
    monkeypatch.setattr(sys, "argv", ["rollout_gen2.py", "-c", "../cfg/config.yml", "--save-dir", "out"])
    with pytest.raises(AssertionError, match="start_datetime"):
        rollout_gen2.main()
    assert (tmp_path / "elsewhere" / "out").is_dir()


def test_repo_gen2_configs_relative_scaler_paths_exist():
    """Every relative scaler_path in config/gen_2 must point at a real file next to its config."""
    missing = []
    for config_path in glob.glob(os.path.join(REPO, "config", "gen_2", "**", "*.yml"), recursive=True):
        with open(config_path) as f:
            conf = yaml.load(f, Loader=yaml.FullLoader)
        if isinstance(conf, dict):
            for where, original, resolved in resolve_config_paths(conf, config_path):
                if where.endswith("scaler_path") and not os.path.isfile(resolved):
                    missing.append(f"{os.path.relpath(config_path, REPO)}: {where}={original!r}")
    assert not missing

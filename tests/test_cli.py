"""Unit tests for credit/cli.py.

All tests run on CPU with no real data files.  External calls (qsub, torchrun,
LLM APIs) are mocked via monkeypatch / unittest.mock.
"""

import argparse
import os
import sys
import subprocess
from unittest import mock

import pytest
import yaml

# ---------------------------------------------------------------------------
# Import the module under test
# ---------------------------------------------------------------------------
import credit.cli as cli
from credit.cli import (
    _prompt,
    _prompt_bool,
    _setup_logging,
    _repo_root,
    _write_reload_config,
    _load_pbs_config,
    _resolve_pbs_opts,
    _build_pbs_script,
    _qsub,
    _compute_chain,
    _print_job_plan,
    _build_rollout_pbs_script,
    _print_ensemble_rollout_plan,
    _find_torchrun,
    _resolve_torchrun,
    _is_ncar_system,
    _agent_read_file,
    _agent_list_files,
    _agent_bash,
    _dispatch_tool,
    _build_parser,
    main,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_minimal_conf(tmp_path, extra=None):
    """Write a minimal YAML config and return its path."""
    conf = {
        "save_loc": str(tmp_path / "save"),
        "trainer": {
            "type": "era5-gen2",
            "epochs": 20,
            "num_epoch": 5,
        },
        "data": {
            "forecast_len": 1,
            "valid_forecast_len": 1,
        },
        "pbs": {
            "project": "TEST0000",
            "walltime": "06:00:00",
            "job_name": "test_job",
            "conda": "/glade/u/home/testuser/.conda/envs/credit",
        },
    }
    if extra:
        conf.update(extra)
    p = tmp_path / "config.yml"
    p.write_text(yaml.dump(conf))
    return str(p)


def _casper_args(**kwargs):
    """Return a minimal Namespace for casper submit."""
    defaults = dict(
        cluster="casper",
        config="config.yml",
        gpus=4,
        nodes=1,
        cpus=8,
        mem="128GB",
        queue="casper",
        gpu_type="a100_80gb",
        walltime="06:00:00",
        account="TEST0000",
        conda_env="/some/env",
        torchrun="/usr/bin/torchrun",
        job_name="credit_gen2",
        dry_run=False,
        reload=False,
        chain=None,
    )
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


def _derecho_args(**kwargs):
    """Return a minimal Namespace for derecho submit."""
    defaults = dict(
        cluster="derecho",
        config="config.yml",
        gpus=4,
        nodes=1,
        cpus=64,
        mem="480GB",
        queue="main",
        gpu_type="a100_80gb",
        walltime="12:00:00",
        account="TEST0000",
        conda_env="/glade/work/benkirk/conda-envs/credit-derecho-torch28-nccl221",
        torchrun=None,
        job_name="credit_gen2",
        dry_run=False,
        reload=False,
        chain=None,
    )
    defaults.update(kwargs)
    return argparse.Namespace(**defaults)


# ===========================================================================
# TestPrompt
# ===========================================================================


class TestPrompt:
    """Tests for _prompt and _prompt_bool."""

    def test_prompt_returns_input(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _: "hello")
        assert _prompt("Enter something") == "hello"

    def test_prompt_uses_default_on_empty(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _: "  ")
        assert _prompt("Enter something", default="mydefault") == "mydefault"

    def test_prompt_no_default_empty_returns_empty(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _: "")
        assert _prompt("Enter something") == ""

    def test_prompt_default_shown_in_hint(self, monkeypatch):
        calls = []
        monkeypatch.setattr("builtins.input", lambda s: calls.append(s) or "")
        _prompt("My question", default="42")
        assert "[42]" in calls[0]

    def test_prompt_empty_default_shows_no_brackets(self, monkeypatch):
        calls = []
        monkeypatch.setattr("builtins.input", lambda s: calls.append(s) or "")
        assert _prompt("My question", default="") == ""
        assert "[]" not in calls[0]

    def test_prompt_bool_yes(self, monkeypatch):
        for val in ("y", "yes", "Y", "YES"):
            monkeypatch.setattr("builtins.input", lambda _, v=val: v)
            assert _prompt_bool("Enable?") is True

    def test_prompt_bool_no(self, monkeypatch):
        for val in ("n", "no", "N", "NO"):
            monkeypatch.setattr("builtins.input", lambda _, v=val: v)
            assert _prompt_bool("Enable?") is False

    def test_prompt_bool_empty_uses_default_true(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _: "")
        assert _prompt_bool("Enable?", default=True) is True

    def test_prompt_bool_empty_uses_default_false(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _: "")
        assert _prompt_bool("Enable?", default=False) is False

    def test_prompt_bool_hint_shows_yn(self, monkeypatch):
        calls = []
        monkeypatch.setattr("builtins.input", lambda s: calls.append(s) or "")
        _prompt_bool("Enable?", default=True)
        assert "Y/n" in calls[0]

    def test_prompt_bool_hint_shows_ny(self, monkeypatch):
        calls = []
        monkeypatch.setattr("builtins.input", lambda s: calls.append(s) or "")
        _prompt_bool("Enable?", default=False)
        assert "y/N" in calls[0]


# ===========================================================================
# TestSetupLogging
# ===========================================================================


class TestSetupLogging:
    """Tests for _setup_logging."""

    def test_no_exception(self):
        import logging

        _setup_logging(logging.WARNING)

    def test_no_exception_debug(self):
        import logging

        _setup_logging(logging.DEBUG)


# ===========================================================================
# TestRepoRoot
# ===========================================================================


class TestRepoRoot:
    """Tests for _repo_root."""

    def test_returns_string(self):
        r = _repo_root()
        assert isinstance(r, str)

    def test_is_absolute(self):
        assert os.path.isabs(_repo_root())

    def test_points_to_directory(self):
        # May not exist in all envs but must be a reasonable path
        r = _repo_root()
        assert r  # non-empty


# ===========================================================================
# TestWriteReloadConfig
# ===========================================================================


class TestWriteReloadConfig:
    """Tests for _write_reload_config."""

    def test_creates_file(self, tmp_path):
        config_path = _make_minimal_conf(tmp_path)
        reload_path = _write_reload_config(config_path)
        assert os.path.exists(reload_path)

    def test_reload_fields_set(self, tmp_path):
        config_path = _make_minimal_conf(tmp_path)
        reload_path = _write_reload_config(config_path)
        with open(reload_path) as f:
            conf = yaml.safe_load(f)
        trainer = conf["trainer"]
        assert trainer["load_weights"] is True
        assert trainer["load_optimizer"] is True
        assert trainer["load_scaler"] is True
        assert trainer["load_scheduler"] is True
        assert trainer["reload_epoch"] is True

    def test_written_to_save_loc(self, tmp_path):
        config_path = _make_minimal_conf(tmp_path)
        reload_path = _write_reload_config(config_path)
        assert reload_path.endswith("config_reload.yml")

    def test_returns_path_string(self, tmp_path):
        config_path = _make_minimal_conf(tmp_path)
        result = _write_reload_config(config_path)
        assert isinstance(result, str)


# ===========================================================================
# TestLoadPbsConfig
# ===========================================================================


class TestLoadPbsConfig:
    """Tests for _load_pbs_config."""

    def test_returns_pbs_section(self, tmp_path):
        conf = {"pbs": {"project": "MYACCT", "walltime": "04:00:00", "conda": "/envs/credit"}}
        p = tmp_path / "cfg.yml"
        p.write_text(yaml.dump(conf))
        result = _load_pbs_config(str(p))
        assert result["project"] == "MYACCT"
        assert result["walltime"] == "04:00:00"

    def test_missing_pbs_exits(self, tmp_path):
        conf = {"trainer": {"type": "era5-gen2"}}
        p = tmp_path / "cfg.yml"
        p.write_text(yaml.dump(conf))
        with pytest.raises(SystemExit):
            _load_pbs_config(str(p))

    def test_missing_conda_exits(self, tmp_path):
        conf = {"pbs": {"project": "MYACCT", "walltime": "04:00:00"}}
        p = tmp_path / "cfg.yml"
        p.write_text(yaml.dump(conf))
        with pytest.raises(SystemExit):
            _load_pbs_config(str(p))

    def test_nonexistent_file_raises(self, tmp_path):
        with pytest.raises((FileNotFoundError, OSError)):
            _load_pbs_config(str(tmp_path / "does_not_exist.yml"))

    def test_broken_yaml_raises(self, tmp_path):
        p = tmp_path / "bad.yml"
        p.write_text("key: [broken yaml")
        import yaml as _yaml

        with pytest.raises(_yaml.YAMLError):
            _load_pbs_config(str(p))


# ===========================================================================
# TestResolvePbsOpts
# ===========================================================================


class TestResolvePbsOpts:
    """Tests for _resolve_pbs_opts."""

    def _minimal_args(self, **kwargs):
        defaults = dict(
            cluster="casper",
            account=None,
            walltime=None,
            gpus=None,
            nodes=None,
            cpus=None,
            mem=None,
            queue=None,
            gpu_type=None,
            conda_env=None,
        )
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    def test_cli_flag_takes_precedence(self):
        args = self._minimal_args(cluster="casper", account="MYACCT")
        pbs_cfg = {"project": "OTHER"}
        r = _resolve_pbs_opts(args, pbs_cfg)
        assert r.account == "MYACCT"

    def test_cli_flag_beats_config_and_env(self, monkeypatch):
        monkeypatch.setenv("PBS_ACCOUNT", "ENV_ACCOUNT")
        r = _resolve_pbs_opts(self._minimal_args(account="MYACCT"), {"project": "OTHER"})
        assert r.account == "MYACCT"

    def test_config_beats_env(self, monkeypatch):
        monkeypatch.setenv("PBS_ACCOUNT", "ENV_ACCOUNT")
        assert _resolve_pbs_opts(self._minimal_args(), {"project": "FROMCONFIG"}).account == "FROMCONFIG"

    def test_empty_config_account_falls_through_to_env(self, monkeypatch):
        monkeypatch.setenv("PBS_ACCOUNT", "ENV_ACCOUNT")
        assert _resolve_pbs_opts(self._minimal_args(), {"project": ""}).account == "ENV_ACCOUNT"

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_cli_account_falls_through(self, monkeypatch, blank):
        # A wrapper passing --account "$PROJ" with $PROJ unset must not block the config/env fallback.
        monkeypatch.setenv("PBS_ACCOUNT", "ENV_ACCOUNT")
        assert _resolve_pbs_opts(self._minimal_args(account=blank), {}).account == "ENV_ACCOUNT"
        assert _resolve_pbs_opts(self._minimal_args(account=blank), {"project": "CFG"}).account == "CFG"

    def test_blank_env_account_is_unset(self, monkeypatch):
        monkeypatch.setenv("PBS_ACCOUNT", "  ")
        with pytest.raises(SystemExit):
            _resolve_pbs_opts(self._minimal_args(), {})

    def test_account_is_stripped(self, monkeypatch):
        assert _resolve_pbs_opts(self._minimal_args(account=" MYACCT "), {}).account == "MYACCT"

    def test_dry_run_without_account_uses_placeholder(self, monkeypatch, capsys):
        # A preview shouldn't need an account: render a placeholder and warn instead of exiting.
        monkeypatch.delenv("PBS_ACCOUNT", raising=False)
        r = _resolve_pbs_opts(self._minimal_args(dry_run=True), {})
        assert r.account == "<UNSET>"
        assert "PBS_ACCOUNT" in capsys.readouterr().err

    def test_falls_back_to_pbs_cfg(self):
        args = self._minimal_args(cluster="casper", account=None)
        pbs_cfg = {"project": "FROMCONFIG"}
        r = _resolve_pbs_opts(args, pbs_cfg)
        assert r.account == "FROMCONFIG"

    def test_uses_alias_account(self):
        args = self._minimal_args(cluster="casper")
        pbs_cfg = {"account": "ALIAS_ACCT"}
        r = _resolve_pbs_opts(args, pbs_cfg)
        assert r.account == "ALIAS_ACCT"

    def test_casper_defaults(self):
        args = self._minimal_args(cluster="casper")
        r = _resolve_pbs_opts(args, {})
        assert r.cpus == 8
        # mem scales with the GPU count (4 of 8 "any GPGPU" slots)
        assert r.mem == "512GB"
        assert r.queue == "casper@casper-pbs"

    def test_casper_mem_scales_with_gpus(self):
        args = self._minimal_args(cluster="casper", gpus=1)
        assert _resolve_pbs_opts(args, {}).mem == "64GB"

        args = self._minimal_args(cluster="casper", gpus=4, gpu_type="a100_80gb")
        assert _resolve_pbs_opts(args, {}).mem == "960GB"

    def test_explicit_mem_beats_gpu_scaling(self):
        args = self._minimal_args(cluster="casper", gpus=1, mem="256GB")
        assert _resolve_pbs_opts(args, {}).mem == "256GB"

        args = self._minimal_args(cluster="casper", gpus=1)
        assert _resolve_pbs_opts(args, {"mem": "200GB"}).mem == "200GB"

    def test_cross_cluster_queue_is_rejected(self, capsys):
        # A Derecho pbs block submitted to Casper: qsub would reject 'main' only
        # after submission, so _resolve_pbs_opts must catch it first.
        args = self._minimal_args(cluster="casper")
        with pytest.raises(SystemExit) as exc:
            _resolve_pbs_opts(args, {"queue": "main"})
        assert exc.value.code == 1
        assert "Derecho queue" in capsys.readouterr().err

        args = self._minimal_args(cluster="derecho")
        with pytest.raises(SystemExit):
            _resolve_pbs_opts(args, {"queue": "casper"})

    def test_queue_valid_or_unknown_passes(self):
        # Shared, cluster-correct, ``@server``-suffixed, and site-specific queue
        # names must all survive the cross-cluster check.
        assert _resolve_pbs_opts(self._minimal_args(cluster="casper"), {"queue": "gpudev"}).queue.startswith("gpudev@")
        assert _resolve_pbs_opts(self._minimal_args(cluster="derecho"), {"queue": "gpudev"}).queue.startswith("gpudev@")
        assert _resolve_pbs_opts(self._minimal_args(cluster="casper"), {"queue": "largemem"}).queue == (
            "largemem@casper-pbs"
        )
        assert _resolve_pbs_opts(self._minimal_args(cluster="casper"), {"queue": "casper@casper-pbs"}).queue == (
            "casper@casper-pbs"
        )
        assert _resolve_pbs_opts(self._minimal_args(cluster="derecho"), {"queue": "some_new_queue"}).queue == (
            "some_new_queue@desched1"
        )

    def test_queue_flag_overrides_bad_config_queue(self):
        args = self._minimal_args(cluster="casper", queue="casper")
        assert _resolve_pbs_opts(args, {"queue": "main"}).queue == "casper@casper-pbs"

    def test_derecho_defaults(self):
        args = self._minimal_args(cluster="derecho")
        r = _resolve_pbs_opts(args, {})
        assert r.cpus == 64
        assert r.mem == "480GB"
        assert r.queue == "main@desched1"

    def test_gpus_alias(self):
        args = self._minimal_args(cluster="casper", gpus=None)
        pbs_cfg = {"gpus": 2}
        r = _resolve_pbs_opts(args, pbs_cfg)
        assert r.gpus == 2

    def test_gpus_ngpus_alias(self):
        args = self._minimal_args(cluster="casper", gpus=None)
        pbs_cfg = {"ngpus": 3}
        r = _resolve_pbs_opts(args, pbs_cfg)
        assert r.gpus == 3

    def test_conda_env_alias(self):
        args = self._minimal_args(cluster="casper", conda_env=None)
        pbs_cfg = {"conda_env": "/some/env"}
        r = _resolve_pbs_opts(args, pbs_cfg)
        assert r.conda_env == "/some/env"

    def test_does_not_mutate_original(self):
        args = self._minimal_args(cluster="casper", account="ORIG")
        pbs_cfg = {}
        r = _resolve_pbs_opts(args, pbs_cfg)
        assert args.account == "ORIG"
        assert r is not args


# ===========================================================================
# TestBuildPbsScript
# ===========================================================================


class TestBuildPbsScript:
    """Tests for _build_pbs_script."""

    def test_casper_contains_pbs_directives(self):
        args = _casper_args()
        script = _build_pbs_script(args, "/path/to/config.yml", "/path/to/repo")
        assert "#!/bin/bash" in script
        assert "#PBS -N" in script
        assert "#PBS -l select=" in script
        assert "#PBS -l walltime=" in script
        assert "#PBS -A" in script

    def test_casper_script_has_torchrun(self):
        args = _casper_args(torchrun="/usr/bin/torchrun")
        script = _build_pbs_script(args, "/path/to/config.yml", "/path/to/repo")
        assert "torchrun" in script
        assert "--standalone" in script

    def test_derecho_single_node_standalone(self):
        args = _derecho_args(nodes=1)
        script = _build_pbs_script(args, "/path/to/config.yml", "/path/to/repo")
        assert "--standalone" in script
        assert "#PBS -A" in script

    def test_derecho_multi_node_mpiexec(self):
        args = _derecho_args(nodes=2)
        script = _build_pbs_script(args, "/path/to/config.yml", "/path/to/repo")
        assert "mpiexec" in script
        assert "--rdzv-backend" not in script
        assert "python " in script

    def test_depend_on_added(self):
        args = _casper_args(torchrun="/usr/bin/torchrun")
        script = _build_pbs_script(args, "/cfg.yml", "/repo", depend_on="12345.pbs")
        assert "afterok:12345.pbs" in script

    def test_depend_on_absent_when_none(self):
        args = _casper_args(torchrun="/usr/bin/torchrun")
        script = _build_pbs_script(args, "/cfg.yml", "/repo", depend_on=None)
        assert "afterok" not in script

    def test_account_override(self):
        args = _casper_args(account="ORIGINAL", torchrun="/usr/bin/torchrun")
        script = _build_pbs_script(args, "/cfg.yml", "/repo", account="OVERRIDE")
        assert "OVERRIDE" in script

    def test_job_name_in_script(self):
        args = _casper_args(job_name="my_special_job", torchrun="/usr/bin/torchrun")
        script = _build_pbs_script(args, "/cfg.yml", "/repo")
        assert "my_special_job" in script

    def test_config_path_in_script(self):
        args = _casper_args(torchrun="/usr/bin/torchrun")
        script = _build_pbs_script(args, "/my/config.yml", "/repo")
        assert "/my/config.yml" in script

    def test_repo_path_in_script(self):
        args = _casper_args(torchrun="/usr/bin/torchrun")
        script = _build_pbs_script(args, "/cfg.yml", "/my/repo")
        assert "/my/repo" in script


# ===========================================================================
# TestResolveTorchrun
# ===========================================================================


class TestResolveTorchrun:
    def test_bare_name_resolves_at_runtime(self):
        # A bare env name must NOT be treated as a CWD-relative directory
        # (the repo's ``credit/`` package dir made ``conda: credit`` yield a
        # bogus ``credit/bin/torchrun``); it resolves at runtime instead.
        tr = _resolve_torchrun("credit")
        assert tr.endswith("/bin/torchrun")
        assert tr.startswith("${CONDA_PREFIX:-")

    def test_bare_name_does_not_assume_conda_base_envs_dir(self):
        # envs living outside the base install (envs_dirs in ~/.condarc) are
        # not under $(conda info --base)/envs, so that path must not be built.
        tr = _resolve_torchrun("credit")
        assert "conda info --base" not in tr
        # $CONDA_PREFIX from the script's `conda activate`, else lookup by name
        assert "conda info --envs" in tr
        assert "n=credit " in tr

    def test_bare_name_ignores_matching_cwd_dir(self, monkeypatch, tmp_path):
        (tmp_path / "credit").mkdir()
        monkeypatch.chdir(tmp_path)
        assert not _resolve_torchrun("credit").startswith("credit/")

    def test_full_path_used_directly(self):
        assert _resolve_torchrun("/opt/envs/credit") == "/opt/envs/credit/bin/torchrun"

    def test_none_falls_back_to_find_torchrun(self):
        assert _resolve_torchrun(None) == _find_torchrun()


# ===========================================================================
# TestQsub
# ===========================================================================


class TestQsub:
    """Tests for _qsub — mocks subprocess.run."""

    def test_calls_qsub(self, monkeypatch):
        captured = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            return mock.MagicMock(returncode=0, stdout="12345.pbs\n", stderr="")

        monkeypatch.setattr(subprocess, "run", fake_run)
        result = _qsub("#!/bin/bash\necho hello")
        assert os.path.basename(captured["cmd"][0]) == "qsub"  # /opt/pbs/bin/qsub where that exists
        assert result == "12345.pbs"

    def test_strips_whitespace_from_job_id(self, monkeypatch):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **kw: mock.MagicMock(returncode=0, stdout="  99999.pbs  \n", stderr=""),
        )
        assert _qsub("script") == "99999.pbs"

    def test_raises_on_failure(self, monkeypatch):
        # credit submit reports it ("qsub failed: ...") and exits 1; see test_submit_exits_when_qsub_fails.
        from credit.runs import SchedulerError

        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **kw: mock.MagicMock(returncode=1, stdout="", stderr="qsub: bad script"),
        )
        with pytest.raises(SchedulerError, match="qsub: bad script"):
            _qsub("script")


# ===========================================================================
# TestComputeChain
# ===========================================================================


class TestComputeChain:
    """Tests for _compute_chain."""

    def test_explicit_chain_returned(self, tmp_path):
        config_path = _make_minimal_conf(tmp_path)
        args = argparse.Namespace(chain=7, config=config_path)
        assert _compute_chain(args) == 7

    def test_computed_from_config(self, tmp_path):
        config_path = _make_minimal_conf(tmp_path)
        # epochs=20, num_epoch=5 → ceil(20/5) = 4
        args = argparse.Namespace(chain=None, config=config_path)
        assert _compute_chain(args) == 4

    def test_ceil_division(self, tmp_path):
        conf = {
            "trainer": {"epochs": 22, "num_epoch": 5},
            "save_loc": str(tmp_path / "save"),
        }
        p = tmp_path / "cfg.yml"
        p.write_text(yaml.dump(conf))
        args = argparse.Namespace(chain=None, config=str(p))
        assert _compute_chain(args) == 5  # ceil(22/5) = 5

    def test_fallback_to_one_on_missing_keys(self, tmp_path):
        conf = {"trainer": {}}
        p = tmp_path / "cfg.yml"
        p.write_text(yaml.dump(conf))
        args = argparse.Namespace(chain=None, config=str(p))
        assert _compute_chain(args) == 1

    def test_fallback_to_one_on_missing_file(self, tmp_path):
        args = argparse.Namespace(chain=None, config=str(tmp_path / "no_file.yml"))
        assert _compute_chain(args) == 1


# ===========================================================================
# TestPrintJobPlan
# ===========================================================================


def _inject_preflight(mem_gb=0.0):
    """Context manager: injects a fake preflight module into sys.modules."""
    import types
    import sys
    from contextlib import contextmanager

    @contextmanager
    def _ctx():
        key = "credit.trainers.preflight"
        fake = types.ModuleType(key)
        fake.estimate_dataloader_memory_gib = lambda conf: mem_gb
        old = sys.modules.get(key)
        sys.modules[key] = fake
        try:
            yield
        finally:
            if old is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = old

    return _ctx()


class TestPrintJobPlan:
    """Tests for _print_job_plan — just verifies it doesn't raise."""

    def test_no_exception_casper(self, tmp_path, caplog):
        import logging

        config_path = _make_minimal_conf(tmp_path)
        args = _casper_args(config=config_path)

        with caplog.at_level(logging.INFO), _inject_preflight(0.0):
            _print_job_plan(args, n_jobs=3)

        assert "Job plan" in caplog.text

    def test_no_exception_derecho(self, tmp_path, caplog):
        import logging

        config_path = _make_minimal_conf(tmp_path)
        args = _derecho_args(config=config_path, nodes=2)

        with caplog.at_level(logging.INFO), _inject_preflight(5.0):
            _print_job_plan(args, n_jobs=1)

        assert "derecho" in caplog.text

    def test_bad_config_no_exception(self, tmp_path):
        args = _casper_args(config=str(tmp_path / "no_file.yml"))

        with _inject_preflight(0.0):
            _print_job_plan(args, n_jobs=1)


# ===========================================================================
# TestBuildRolloutPbsScript
# ===========================================================================


class TestBuildRolloutPbsScript:
    """Tests for _build_rollout_pbs_script."""

    def test_casper_contains_pbs_directives(self):
        args = _casper_args(job_name="rollout_job", torchrun="/usr/bin/torchrun")
        script = _build_rollout_pbs_script(args, "/cfg.yml", "/repo", subset=1, n_subsets=5)
        assert "#!/bin/bash" in script
        assert "#PBS -N" in script
        assert "subset 1 of 5" in script

    def test_casper_subset_in_torchrun_call(self):
        args = _casper_args(torchrun="/usr/bin/torchrun")
        script = _build_rollout_pbs_script(args, "/cfg.yml", "/repo", subset=3, n_subsets=10)
        assert "--subset 3" in script
        assert "--no_subset 10" in script

    def test_derecho_subset_in_torchrun_call(self):
        args = _derecho_args(job_name="rollout_job")
        script = _build_rollout_pbs_script(args, "/cfg.yml", "/repo", subset=2, n_subsets=8)
        assert "--subset 2" in script
        assert "--no_subset 8" in script

    def test_job_name_truncated_and_tagged(self):
        # job_name[:10] + -01of05
        args = _casper_args(job_name="my_very_long_job_name", torchrun="/usr/bin/torchrun")
        script = _build_rollout_pbs_script(args, "/cfg.yml", "/repo", subset=1, n_subsets=5)
        # Name should be truncated to first 10 chars + suffix
        assert "my_very_lo" in script or "01of05" in script


# ===========================================================================
# TestPrintEnsembleRolloutPlan
# ===========================================================================


class TestPrintEnsembleRolloutPlan:
    """Tests for _print_ensemble_rollout_plan."""

    def test_no_exception(self, caplog):
        import logging

        args = _casper_args()
        with caplog.at_level(logging.INFO):
            _print_ensemble_rollout_plan(args, n_jobs=5, n_forecasts=50, ensemble_size=4)
        assert "Ensemble rollout plan" in caplog.text

    def test_shows_n_jobs(self, caplog):
        import logging

        args = _casper_args()
        with caplog.at_level(logging.INFO):
            _print_ensemble_rollout_plan(args, n_jobs=8, n_forecasts=40, ensemble_size=2)
        assert "8" in caplog.text

    def test_shows_total_forecasts(self, caplog):
        import logging

        args = _casper_args()
        with caplog.at_level(logging.INFO):
            _print_ensemble_rollout_plan(args, n_jobs=5, n_forecasts=10, ensemble_size=3)
        # 10 forecasts × 3 ensemble = 30 total
        assert "30" in caplog.text


# ===========================================================================
# TestFindTorchrun
# ===========================================================================


class TestFindTorchrun:
    """Tests for _find_torchrun."""

    def test_returns_path_from_which(self, monkeypatch):
        import shutil

        monkeypatch.setattr(shutil, "which", lambda _: "/usr/local/bin/torchrun")
        result = _find_torchrun()
        assert result == "/usr/local/bin/torchrun"

    def test_falls_back_to_torchrun_string(self, monkeypatch, tmp_path):
        import shutil

        monkeypatch.setattr(shutil, "which", lambda _: None)
        # Make sure fallback path does not exist
        monkeypatch.setenv("HOME", str(tmp_path))
        result = _find_torchrun()
        assert "torchrun" in result

    def test_returns_string(self, monkeypatch):
        import shutil

        monkeypatch.setattr(shutil, "which", lambda _: None)
        result = _find_torchrun()
        assert isinstance(result, str)


# ===========================================================================
# TestIsNcarSystem
# ===========================================================================


class TestIsNcarSystem:
    """Tests for _is_ncar_system."""

    def test_casper_hostname(self, monkeypatch):
        import socket

        monkeypatch.setattr(socket, "gethostname", lambda: "casper01.ucar.edu")
        assert _is_ncar_system() is True

    def test_derecho_hostname(self, monkeypatch):
        import socket

        monkeypatch.setattr(socket, "gethostname", lambda: "derecho05.hpc.ucar.edu")
        assert _is_ncar_system() is True

    def test_unknown_hostname(self, monkeypatch):
        import socket

        monkeypatch.setattr(socket, "gethostname", lambda: "myworkstation.local")
        assert _is_ncar_system() is False

    def test_crhtc_hostname(self, monkeypatch):
        import socket

        monkeypatch.setattr(socket, "gethostname", lambda: "crhtc14")
        assert _is_ncar_system() is True

    def test_crlogin_hostname(self, monkeypatch):
        import socket

        monkeypatch.setattr(socket, "gethostname", lambda: "crlogin01")
        assert _is_ncar_system() is True


# ===========================================================================
# TestAgentReadFile
# ===========================================================================


class TestAgentReadFile:
    """Tests for _agent_read_file."""

    def test_reads_existing_file(self, tmp_path):
        f = tmp_path / "hello.txt"
        f.write_text("line1\nline2\nline3")
        result = _agent_read_file(str(f))
        assert "line1" in result
        assert "line3" in result

    def test_missing_file_returns_message(self, tmp_path):
        result = _agent_read_file(str(tmp_path / "missing.txt"))
        assert "not found" in result.lower() or "File not found" in result

    def test_tail_limits_lines(self, tmp_path):
        f = tmp_path / "big.txt"
        lines = [f"line{i}" for i in range(100)]
        f.write_text("\n".join(lines))
        result = _agent_read_file(str(f), tail=10)
        assert "line99" in result
        assert "line0" not in result

    def test_tail_zero_returns_all(self, tmp_path):
        f = tmp_path / "full.txt"
        lines = [f"line{i}" for i in range(20)]
        f.write_text("\n".join(lines))
        result = _agent_read_file(str(f), tail=0)
        assert "line0" in result
        assert "line19" in result

    def test_omission_message_when_truncated(self, tmp_path):
        f = tmp_path / "large.txt"
        f.write_text("\n".join([f"x{i}" for i in range(50)]))
        result = _agent_read_file(str(f), tail=5)
        assert "omitted" in result

    def test_large_file_blocked(self, tmp_path):
        f = tmp_path / "huge.txt"
        with mock.patch("pathlib.Path.stat") as stat_mock:
            stat_result = mock.MagicMock()
            stat_result.st_size = 20 * 1024 * 1024  # 20 MB
            stat_mock.return_value = stat_result
            # Need the file to exist
            f.write_text("data")
            result = _agent_read_file(str(f))
        assert "too large" in result.lower()


# ===========================================================================
# TestAgentListFiles
# ===========================================================================


class TestAgentListFiles:
    """Tests for _agent_list_files."""

    def test_finds_files(self, tmp_path, monkeypatch):
        (tmp_path / "a.yml").write_text("a")
        (tmp_path / "b.yml").write_text("b")
        monkeypatch.chdir(tmp_path)
        result = _agent_list_files("*.yml")
        assert "a.yml" in result
        assert "b.yml" in result

    def test_no_match_returns_message(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        result = _agent_list_files("*.nonexistent_ext")
        assert "No files matched" in result

    def test_returns_at_most_200(self, tmp_path, monkeypatch):
        for i in range(250):
            (tmp_path / f"f{i:03d}.txt").write_text(str(i))
        monkeypatch.chdir(tmp_path)
        result = _agent_list_files("*.txt")
        # At most 200 lines returned
        lines = [line for line in result.split("\n") if line.strip()]
        assert len(lines) <= 200


# ===========================================================================
# TestAgentBash
# ===========================================================================


class TestAgentBash:
    """Tests for _agent_bash."""

    def test_allowed_command_runs(self):
        result = _agent_bash("echo hello_credit")
        assert "hello_credit" in result

    def test_blocked_rm(self):
        result = _agent_bash("rm -rf /tmp/something")
        assert "Blocked" in result

    def test_blocked_git_commit(self):
        result = _agent_bash("git commit -m 'test'")
        assert "Blocked" in result

    def test_blocked_pip_install(self):
        result = _agent_bash("pip install requests")
        assert "Blocked" in result

    def test_blocked_sudo(self):
        result = _agent_bash("sudo ls /root")
        assert "Blocked" in result

    def test_blocked_qdel(self):
        result = _agent_bash("qdel 12345")
        assert "Blocked" in result

    def test_blocked_wget(self):
        result = _agent_bash("wget http://example.com")
        assert "Blocked" in result

    def test_empty_output_returns_no_output_message(self, monkeypatch):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **kw: mock.MagicMock(returncode=0, stdout="", stderr=""),
        )
        result = _agent_bash("echo")
        # Command runs successfully; mock returns empty
        assert "(no output)" in result or result == "(no output)"

    def test_timeout_returns_message(self, monkeypatch):
        def raise_timeout(*a, **kw):
            raise subprocess.TimeoutExpired("cmd", 30)

        monkeypatch.setattr(subprocess, "run", raise_timeout)
        result = _agent_bash("sleep 100")
        assert "timed out" in result.lower()

    def test_large_output_truncated(self, monkeypatch):
        big = "x" * 10000
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *a, **kw: mock.MagicMock(returncode=0, stdout=big, stderr=""),
        )
        result = _agent_bash("cat bigfile")
        assert len(result) <= 8100  # 8000 + some slack


# ===========================================================================
# TestDispatchTool
# ===========================================================================


class TestDispatchTool:
    """Tests for _dispatch_tool."""

    def test_dispatches_read_file(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("dispatch_content")
        result = _dispatch_tool("read_file", {"path": str(f)})
        assert "dispatch_content" in result

    def test_dispatches_list_files(self, tmp_path, monkeypatch):
        (tmp_path / "x.yml").write_text("")
        monkeypatch.chdir(tmp_path)
        result = _dispatch_tool("list_files", {"pattern": "*.yml"})
        assert "x.yml" in result

    def test_dispatches_bash(self):
        result = _dispatch_tool("bash", {"command": "echo dispatch_test"})
        assert "dispatch_test" in result

    def test_unknown_tool(self):
        result = _dispatch_tool("no_such_tool", {})
        assert "Unknown tool" in result


# ===========================================================================
# TestBuildParser
# ===========================================================================


class TestBuildParser:
    """Tests for _build_parser — verifies all subcommands are registered."""

    def test_returns_argument_parser(self):
        parser = _build_parser()
        assert isinstance(parser, argparse.ArgumentParser)

    @pytest.mark.parametrize(
        "subcmd",
        ["train", "rollout", "rollout-ensemble", "realtime", "submit", "plot", "ask", "convert", "init"],
    )
    def test_subcommand_exists(self, subcmd):
        parser = _build_parser()
        # Parsing --help for the subcommand should not raise
        with pytest.raises(SystemExit) as exc_info:
            parser.parse_args([subcmd, "--help"])
        assert exc_info.value.code == 0

    def test_train_requires_config(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["train"])

    def test_submit_requires_cluster(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["submit", "-c", "cfg.yml"])

    def test_init_default_grid(self):
        parser = _build_parser()
        args = parser.parse_args(["init", "-o", "out.yml"])
        assert args.grid == "0.25deg"

    def test_init_default_model(self):
        parser = _build_parser()
        args = parser.parse_args(["init", "-o", "out.yml"])
        assert args.model == "wxformer"

    def test_rollout_defaults(self):
        parser = _build_parser()
        args = parser.parse_args(["rollout", "-c", "cfg.yml"])
        assert args.mode is None  # inference.mode from the config applies unless -m is given
        assert args.procs == 4
        assert args.run_mode is None and args.init_time is None and args.save_dir is None

    def test_rollout_overrides_forwarded(self, monkeypatch):
        import credit.applications.rollout_gen2 as rollout_gen2
        from credit.cli._submit import _rollout

        seen = {}
        monkeypatch.setattr(rollout_gen2, "main", lambda: seen.setdefault("argv", list(sys.argv)))
        monkeypatch.setattr(sys, "argv", sys.argv)
        args = _build_parser().parse_args(
            [
                "rollout",
                "-c",
                "cfg.yml",
                "--run-mode",
                "single",
                "--init-time",
                "2020-06-01T00",
                "--save-dir",
                "/out",
                "-m",
                "none",
            ]
        )
        _rollout(args)
        assert seen["argv"] == [
            "credit-rollout",
            "-c",
            "cfg.yml",
            "-p",
            "4",
            "--run-mode",
            "single",
            "--init-time",
            "2020-06-01T00:00:00",
            "--save-dir",
            "/out",
            "--mode",
            "none",
        ]

    def test_rollout_rejects_unknown_run_mode(self):
        with pytest.raises(SystemExit):
            _build_parser().parse_args(["rollout", "-c", "cfg.yml", "--run-mode", "hindcast"])

    def test_rollout_rejects_unknown_mode(self):
        with pytest.raises(SystemExit):
            _build_parser().parse_args(["rollout", "-c", "cfg.yml", "-m", "mpi"])

    @pytest.mark.parametrize("bad", ["2020060100", "not-a-date", "2020-06-01T00-07:00"])
    def test_rollout_rejects_bad_init_time(self, bad):
        with pytest.raises(SystemExit):
            _build_parser().parse_args(["rollout", "-c", "cfg.yml", "--init-time", bad])

    def _forwarded_argv(self, monkeypatch, cli_args):
        import credit.applications.rollout_gen2 as rollout_gen2
        from credit.cli._submit import _rollout

        seen = {}
        monkeypatch.setattr(rollout_gen2, "main", lambda: seen.setdefault("argv", list(sys.argv)))
        monkeypatch.setattr(sys, "argv", sys.argv)
        _rollout(_build_parser().parse_args(["rollout", "-c", "cfg.yml", *cli_args]))
        return seen.get("argv")

    def test_rollout_unset_flags_not_forwarded(self, monkeypatch):
        assert self._forwarded_argv(monkeypatch, []) == ["credit-rollout", "-c", "cfg.yml", "-p", "4"]

    def test_rollout_utc_init_time_normalized(self, monkeypatch):
        argv = self._forwarded_argv(monkeypatch, ["--init-time", "2020-06-01T06Z"])
        assert argv[-2:] == ["--init-time", "2020-06-01T06:00:00"]

    def test_rollout_ensemble_size_rejected(self, monkeypatch):
        with pytest.raises(SystemExit, match="ensemble-size"):
            self._forwarded_argv(monkeypatch, ["--ensemble-size", "50"])

    def test_rollout_init_time_conflicts_with_batch(self, monkeypatch):
        with pytest.raises(SystemExit, match="conflicts with --run-mode batch"):
            self._forwarded_argv(monkeypatch, ["--run-mode", "batch", "--init-time", "2020-06-01T00"])

    def test_rollout_gen2_parser_accepts_forwarded_argv(self, monkeypatch):
        """Contract: rollout_gen2's own parser accepts everything ``credit rollout`` forwards."""
        from credit.applications.rollout_gen2 import _parse_args

        argv = self._forwarded_argv(
            monkeypatch,
            ["--run-mode", "single", "--init-time", "2020-06-01T06Z", "--save-dir", "/out", "-m", "none", "-p", "8"],
        )
        args = _parse_args(argv[1:])
        assert args.model_config == "cfg.yml"
        assert args.num_cpus == 8
        assert args.run_mode == "single"
        assert args.init_time == "2020-06-01T06:00:00"
        assert args.save_dir == "/out"
        assert args.mode == "none"

    def test_rollout_gen2_parser_accepts_minimal_forwarded_argv(self, monkeypatch):
        from credit.applications.rollout_gen2 import _parse_args

        args = _parse_args(self._forwarded_argv(monkeypatch, [])[1:])
        assert args.run_mode is None and args.init_time is None and args.save_dir is None and args.mode is None

    def test_rollout_gen2_parser_normalizes_init_time(self):
        from credit.applications.rollout_gen2 import _parse_args

        assert _parse_args(["-c", "cfg.yml", "--init-time", "2020-06-01T06+00:00"]).init_time == "2020-06-01T06:00:00"
        with pytest.raises(SystemExit):
            _parse_args(["-c", "cfg.yml", "--init-time", "2020-06-01T00-07:00"])

    def test_rollout_gen2_parser_rejects_batch_with_init_time(self, capsys):
        from credit.applications.rollout_gen2 import _parse_args

        with pytest.raises(SystemExit):
            _parse_args(["-c", "cfg.yml", "--run-mode", "batch", "--init-time", "2020-06-01T00"])
        assert "conflicts with --run-mode batch" in capsys.readouterr().err

    def test_cli_parser_does_not_import_pandas(self):
        """``credit --help`` / ``credit check`` should not pay for a pandas import."""
        import subprocess

        code = "import sys, credit.cli._parser; print('pandas' in sys.modules)"
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
        assert out.strip() == "False"

    def test_realtime_required_init_time(self):
        parser = _build_parser()
        with pytest.raises(SystemExit):
            parser.parse_args(["realtime", "-c", "cfg.yml"])

    def test_ask_max_turns_default(self):
        parser = _build_parser()
        args = parser.parse_args(["ask", "hello?"])
        assert args.max_turns == 20

    def test_submit_dry_run_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["submit", "--cluster", "casper", "-c", "cfg.yml", "--dry-run"])
        assert args.dry_run is True

    def test_submit_reload_flag(self):
        parser = _build_parser()
        args = parser.parse_args(["submit", "--cluster", "casper", "-c", "cfg.yml", "--reload"])
        assert args.reload is True


# ===========================================================================
# TestMain
# ===========================================================================


class TestMain:
    """Tests for the main() entrypoint."""

    def test_no_args_exits_zero(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["credit"])
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 0

    def test_help_exits_zero(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["credit", "--help"])
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 0

    def test_unknown_command_exits_nonzero(self, monkeypatch):
        monkeypatch.setattr(sys, "argv", ["credit", "unknown_command"])
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code != 0


# ===========================================================================
# TestSubmitDryRun
# ===========================================================================


class TestSubmitDryRun:
    """Tests for _submit in dry-run mode (no qsub calls)."""

    def test_dry_run_casper_prints_script(self, tmp_path, capsys, monkeypatch):
        config_path = _make_minimal_conf(tmp_path)
        args = _casper_args(
            config=config_path,
            dry_run=True,
            chain=1,
            torchrun="/usr/bin/torchrun",
        )

        with _inject_preflight(0.0):
            cli._submit(args)

        out = capsys.readouterr().out
        assert "#PBS" in out

    def test_dry_run_derecho_prints_script(self, tmp_path, capsys):
        config_path = _make_minimal_conf(tmp_path)
        args = _derecho_args(config=config_path, dry_run=True, chain=1, nodes=1)

        with _inject_preflight(0.0):
            cli._submit(args)

        out = capsys.readouterr().out
        assert "#PBS" in out

    def test_dry_run_chain_shows_multiple_scripts(self, tmp_path, capsys):
        config_path = _make_minimal_conf(tmp_path)
        args = _casper_args(
            config=config_path,
            dry_run=True,
            chain=3,
            torchrun="/usr/bin/torchrun",
        )

        with _inject_preflight(0.0):
            cli._submit(args)

        out = capsys.readouterr().out
        assert "Job 1" in out or "1/3" in out
        assert "afterok" in out or "2..3" in out


# ===========================================================================
# TestBlocklist
# ===========================================================================


class TestBlocklist:
    """Verify the blocklist covers expected destructive commands."""

    @pytest.mark.parametrize("bad_cmd", ["rm ", "rmdir", "mv ", "cp ", "> ", ">>", "sudo", "qdel", "git commit"])
    def test_blocklist_entry_blocks_command(self, bad_cmd):
        # Find a blocked command pattern that appears in _AGENT_BASH_BLOCKLIST
        result = _agent_bash(f"{bad_cmd} something")
        assert "Blocked" in result


# ===========================================================================
# TestConvert (auto-transform only — no interactive prompts)
# ===========================================================================


class TestConvertAutoTransform:
    """Test the auto-transform logic in _convert by monkeypatching prompts."""

    def _make_v1_conf(self, tmp_path):
        conf = {
            "trainer": {"type": "era5"},
            "data": {
                "forecast_len": 0,
                "valid_forecast_len": 0,
                "backprop_on_timestep": [0, 1],
            },
            "loss": {"training_loss": "mse"},
        }
        p = tmp_path / "v1_config.yml"
        p.write_text(yaml.dump(conf))
        return str(p)

    def test_auto_converts_trainer_type(self, tmp_path, monkeypatch):
        config_path = self._make_v1_conf(tmp_path)
        out_path = str(tmp_path / "v2.yml")

        # Monkeypatch all interactive input
        answers = iter(
            [
                # _prompt_bool for EMA
                "y",
                # _prompt for ema_decay
                "0.9999",
                # _prompt_bool for tensorboard
                "y",
                # cluster, account, conda, walltime, job_name
                "derecho",
                "TEST0000",
                "credit-env",
                "12:00:00",
                "credit_gen2",
                # nodes, gpus, cpus, mem, queue
                "1",
                "4",
                "64",
                "480GB",
                "main",
                # output path
                out_path,
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _: next(answers))

        args = argparse.Namespace(config=config_path, output=out_path)
        cli._convert(args)

        with open(out_path) as f:
            result = yaml.safe_load(f)
        assert result["trainer"]["type"] == "era5-gen2"

    def test_forecast_len_incremented(self, tmp_path, monkeypatch):
        config_path = self._make_v1_conf(tmp_path)
        out_path = str(tmp_path / "v2.yml")

        answers = iter(
            [
                "y",
                "0.9999",
                "y",
                "derecho",
                "TEST0000",
                "credit-env",
                "12:00:00",
                "credit_gen2",
                "1",
                "4",
                "64",
                "480GB",
                "main",
                out_path,
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _: next(answers))

        args = argparse.Namespace(config=config_path, output=out_path)
        cli._convert(args)

        with open(out_path) as f:
            result = yaml.safe_load(f)
        assert result["data"]["forecast_len"] == 1  # 0 → 1

    def test_ensemble_config_detected_and_kept(self, tmp_path, monkeypatch):
        """Ensemble config (ensemble_size>1) triggers the ensemble section."""
        conf = {
            "trainer": {"type": "era5", "ensemble_size": 4},
            "data": {"forecast_len": 0, "valid_forecast_len": 0},
            "loss": {"training_loss": "crps"},
        }
        p = tmp_path / "ens.yml"
        p.write_text(yaml.dump(conf))
        out_path = str(tmp_path / "ens_gen2.yml")

        # After auto-transforms:
        # EMA y, decay 0.9999, tb y
        # Ensemble: keep y, size 4
        # cluster derecho, acct, conda, walltime, job, nodes, gpus, cpus, mem, queue
        answers = iter(
            [
                "y",
                "0.9999",
                "y",  # EMA + TensorBoard
                "y",
                "4",  # keep ensemble, size
                "derecho",
                "TEST0000",
                "credit-env",
                "12:00:00",
                "credit_gen2",
                "1",
                "4",
                "64",
                "480GB",
                "main",
                out_path,
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _: next(answers))
        args = argparse.Namespace(config=str(p), output=out_path)
        cli._convert(args)
        with open(out_path) as f:
            result = yaml.safe_load(f)
        assert result["trainer"]["ensemble_size"] == 4

    def test_ensemble_config_dropped(self, tmp_path, monkeypatch):
        """User can choose to drop ensemble (ensemble_size → 1)."""
        conf = {
            "trainer": {"type": "era5", "ensemble_size": 4},
            "data": {"forecast_len": 0, "valid_forecast_len": 0},
            "loss": {"training_loss": "crps"},
        }
        p = tmp_path / "ens.yml"
        p.write_text(yaml.dump(conf))
        out_path = str(tmp_path / "ens_gen2.yml")

        answers = iter(
            [
                "y",
                "0.9999",
                "n",  # EMA + no TensorBoard
                "n",  # do NOT keep ensemble
                "derecho",
                "TEST0000",
                "credit-env",
                "12:00:00",
                "credit_gen2",
                "1",
                "4",
                "64",
                "480GB",
                "main",
                out_path,
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _: next(answers))
        args = argparse.Namespace(config=str(p), output=out_path)
        cli._convert(args)
        with open(out_path) as f:
            result = yaml.safe_load(f)
        assert result["trainer"]["ensemble_size"] == 1

    def test_backprop_on_timestep_passthrough(self, tmp_path, monkeypatch):
        config_path = self._make_v1_conf(tmp_path)
        out_path = str(tmp_path / "v2.yml")

        answers = iter(
            [
                "y",
                "0.9999",
                "y",
                "derecho",
                "TEST0000",
                "credit-env",
                "12:00:00",
                "credit_gen2",
                "1",
                "4",
                "64",
                "480GB",
                "main",
                out_path,
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _: next(answers))

        args = argparse.Namespace(config=config_path, output=out_path)
        cli._convert(args)

        with open(out_path) as f:
            result = yaml.safe_load(f)
        assert result["data"]["backprop_on_timestep"] == [0, 1]  # passed through unchanged


# ===========================================================================
# TestCollectRunContext
# ===========================================================================


class TestCollectRunContext:
    """Tests for _collect_run_context."""

    def test_no_config_returns_empty(self):
        args = argparse.Namespace(config=None)
        result = cli._collect_run_context(args)
        assert result == ""

    def test_with_config_includes_content(self, tmp_path):
        conf = {"save_loc": str(tmp_path), "trainer": {"type": "era5-gen2"}}
        p = tmp_path / "cfg.yml"
        p.write_text(yaml.dump(conf))
        args = argparse.Namespace(config=str(p))
        result = cli._collect_run_context(args)
        assert "era5-gen2" in result

    def test_missing_config_returns_empty(self, tmp_path):
        args = argparse.Namespace(config=str(tmp_path / "nonexistent.yml"))
        result = cli._collect_run_context(args)
        # Should not raise; returns empty or partial
        assert isinstance(result, str)

    def test_reads_training_log(self, tmp_path):
        """When a training_log.csv exists in save_loc it should appear in context."""
        save_loc = tmp_path / "run"
        save_loc.mkdir()
        # Write a minimal CSV
        log = save_loc / "training_log.csv"
        log.write_text("epoch,train_loss\n1,1.5\n2,1.2\n")
        conf = {"save_loc": str(save_loc), "trainer": {"type": "era5-gen2"}}
        p = tmp_path / "cfg.yml"
        p.write_text(yaml.dump(conf))
        args = argparse.Namespace(config=str(p))
        result = cli._collect_run_context(args)
        assert "training_log" in result or "train_loss" in result


# ===========================================================================
# TestSubmitReload
# ===========================================================================


class TestSubmitReload:
    """Test _submit with --reload flag (dry-run so no qsub)."""

    def test_reload_uses_run_dir_reload_config(self, tmp_path, capsys):
        # The reload config now lives in the run directory and is written at
        # submit time, so a dry run names it but writes nothing.
        config_path = _make_minimal_conf(tmp_path)
        args = _casper_args(
            config=config_path,
            dry_run=True,
            chain=1,
            reload=True,
            torchrun="/usr/bin/torchrun",
        )
        with _inject_preflight(0.0):
            cli._submit(args)
        save_loc = tmp_path / "save"
        out = capsys.readouterr().out
        assert f"CONFIG={save_loc}/.credit/runs/train-" in out
        assert "/config_reload.yml" in out
        assert not (save_loc / "config_reload.yml").exists()
        assert not (save_loc / ".credit").exists()

    def test_live_reload_writes_reload_config_in_run_dir(self, tmp_path, capsys, monkeypatch):
        config_path = _make_minimal_conf(tmp_path)
        args = _casper_args(config=config_path, dry_run=False, chain=1, reload=True, torchrun="/usr/bin/torchrun")
        monkeypatch.setattr(sys.modules["credit.cli._submit"], "_qsub", lambda script, save_loc=None: "1.pbs")
        with _inject_preflight(0.0):
            cli._submit(args)
        (run_dir,) = [p for p in (tmp_path / "save" / ".credit" / "runs").iterdir() if p.is_dir()]
        assert (run_dir / "config_reload.yml").exists()
        assert (run_dir / "config.yml").exists()

    def test_submit_live_calls_qsub(self, tmp_path, capsys, monkeypatch):
        """Live submit (non-dry-run) should call _qsub at least once."""
        config_path = _make_minimal_conf(tmp_path)
        args = _casper_args(
            config=config_path,
            dry_run=False,
            chain=1,
            reload=False,
            torchrun="/usr/bin/torchrun",
        )
        qsub_calls = []

        def fake_qsub(script, save_loc=None):
            qsub_calls.append(script)
            return "99999.pbs"

        import sys

        _submit_mod = sys.modules["credit.cli._submit"]
        monkeypatch.setattr(_submit_mod, "_qsub", fake_qsub)
        with _inject_preflight(0.0):
            cli._submit(args)

        assert len(qsub_calls) == 1
        out = capsys.readouterr().out
        assert "[SUCCESS] Job 99999 submitted to Casper (PBS).\n" in out
        assert f"  Logs:   {tmp_path / 'save' / 'logs'}\n" in out

    def test_submit_records_run_and_ledger(self, tmp_path, capsys, monkeypatch):
        """credit submit writes run.json, the scripts, submit events, and a ledger entry."""
        import json

        from credit import runs

        config_path = _make_minimal_conf(tmp_path)
        args = _casper_args(config=config_path, dry_run=False, chain=2, reload=False, torchrun="/usr/bin/torchrun")
        ids = iter(["11.casper-pbs", "12.casper-pbs"])
        scripts = []

        def fake_qsub(script, save_loc=None):
            scripts.append(script)
            return next(ids)

        monkeypatch.setattr(sys.modules["credit.cli._submit"], "_qsub", fake_qsub)
        with _inject_preflight(0.0):
            cli._submit(args)

        (entry,) = runs.ledger_index().values()
        run_dir = entry["run_dir"]
        assert entry["created_by"] == "cli" and run_dir.startswith(str(tmp_path / "save" / ".credit" / "runs"))
        record = runs.read_run(run_dir)
        assert [(j["job_id"], j["job_key"], j["depends_on"]) for j in record["jobs"]] == [
            ("11.casper-pbs", "11", None),
            ("12.casper-pbs", "12", "11.casper-pbs"),
        ]
        assert record["target"]["scheduler"] == "pbs" and record["target"]["server"] == "casper-pbs"
        assert f"export CREDIT_RUN_DIR={run_dir}" in scripts[0]
        assert f"CONFIG={run_dir}/config.yml" in scripts[0]
        assert f"CONFIG={run_dir}/config_reload.yml" in scripts[1]
        assert open(os.path.join(run_dir, "scripts", "job-2.sh")).read() == scripts[1]
        # The script copy that was qsub'ed carries the dependency, as it always has.
        assert "#PBS -W depend=afterok:11.casper-pbs" in scripts[1] and "depend=" not in scripts[0]
        with open(os.path.join(run_dir, "events", "submit.jsonl")) as f:
            events = [json.loads(line) for line in f]
        assert [e["type"] for e in events] == [
            "run.created",
            "job.submitting",
            "job.submitted",
            "job.submitting",
            "job.submitted",
        ]
        assert events[1]["data"] == {"index": 1, "job_name": "test_job"}  # the name the script sets
        assert f"  Run:    {record['run_id']}  (credit status {record['run_id']})\n" in capsys.readouterr().out

    def test_submit_exits_when_qsub_fails(self, tmp_path, capsys, monkeypatch):
        """A refused qsub prints the scheduler's message, exits 1, and is logged as job.submit_failed."""
        import json

        from credit import runs
        from credit.runs import SchedulerError

        config_path = _make_minimal_conf(tmp_path)
        args = _casper_args(config=config_path, dry_run=False, chain=2, reload=False, torchrun="/usr/bin/torchrun")
        calls = []

        def fake_qsub(script, save_loc=None):
            calls.append(script)
            raise SchedulerError("qsub: Unknown queue")

        monkeypatch.setattr(sys.modules["credit.cli._submit"], "_qsub", fake_qsub)
        with _inject_preflight(0.0), pytest.raises(SystemExit) as exc:
            cli._submit(args)
        assert exc.value.code == 1 and len(calls) == 1
        assert "qsub failed:\nqsub: Unknown queue\n" in capsys.readouterr().err
        (entry,) = runs.ledger_index().values()
        with open(os.path.join(entry["run_dir"], "events", "submit.jsonl")) as f:
            assert [json.loads(line)["type"] for line in f] == ["run.created", "job.submitting", "job.submit_failed"]

    def test_submit_chain_calls_qsub_multiple(self, tmp_path, capsys, monkeypatch):
        """Chain=3 should call _qsub 3 times."""
        config_path = _make_minimal_conf(tmp_path)
        args = _casper_args(
            config=config_path,
            dry_run=False,
            chain=3,
            reload=False,
            torchrun="/usr/bin/torchrun",
        )
        qsub_calls = []
        counter = [0]

        def fake_qsub(script, save_loc=None):
            counter[0] += 1
            qsub_calls.append(script)
            return f"{counter[0]}000.pbs"

        import sys

        _submit_mod = sys.modules["credit.cli._submit"]
        monkeypatch.setattr(_submit_mod, "_qsub", fake_qsub)
        with _inject_preflight(0.0):
            cli._submit(args)

        assert len(qsub_calls) == 3
        assert "[SUCCESS] Jobs 1000, 2000, 3000 submitted to Casper (PBS).\n" in capsys.readouterr().out


# ===========================================================================
# TestResolvePbsOptsEnv
# ===========================================================================


class TestResolvePbsOptsEnv:
    """Test _resolve_pbs_opts PBS_ACCOUNT environment variable fallback."""

    def test_pbs_account_env_var(self, monkeypatch):
        monkeypatch.setenv("PBS_ACCOUNT", "ENV_ACCOUNT")
        args = argparse.Namespace(
            cluster="casper",
            account=None,
            walltime=None,
            gpus=None,
            nodes=None,
            cpus=None,
            mem=None,
            queue=None,
            gpu_type=None,
            conda_env=None,
        )
        r = _resolve_pbs_opts(args, {})
        assert r.account == "ENV_ACCOUNT"

    def test_missing_account_exits(self, monkeypatch, capsys):
        # No flag, no pbs.project, no $PBS_ACCOUNT: there is no built-in account to fall back to.
        monkeypatch.delenv("PBS_ACCOUNT", raising=False)
        args = argparse.Namespace(
            cluster="casper",
            account=None,
            walltime=None,
            gpus=None,
            nodes=None,
            cpus=None,
            mem=None,
            queue=None,
            gpu_type=None,
            conda_env=None,
        )
        with pytest.raises(SystemExit):
            _resolve_pbs_opts(args, {})
        assert "PBS_ACCOUNT" in capsys.readouterr().err

    def test_empty_env_account_treated_as_unset(self, monkeypatch):
        monkeypatch.setenv("PBS_ACCOUNT", "")
        args = argparse.Namespace(
            cluster="casper",
            account=None,
            walltime=None,
            gpus=None,
            nodes=None,
            cpus=None,
            mem=None,
            queue=None,
            gpu_type=None,
            conda_env=None,
        )
        with pytest.raises(SystemExit):
            _resolve_pbs_opts(args, {})

    def test_all_none_uses_hardcoded_defaults(self, monkeypatch):
        """All CLI fields None and no pbs_cfg settings except the account → cluster defaults fill the rest."""
        monkeypatch.delenv("PBS_ACCOUNT", raising=False)
        args = argparse.Namespace(
            cluster="casper",
            account=None,
            walltime=None,
            gpus=None,
            nodes=None,
            cpus=None,
            mem=None,
            queue=None,
            gpu_type=None,
            conda_env=None,
        )
        r = _resolve_pbs_opts(args, {"project": "TEST_ACCOUNT"})
        # gpu_type has no Casper default — unset means "any NVIDIA GPGPU"
        assert r.gpu_type is None
        assert r.walltime == "12:00:00"


# ===========================================================================
# TestConvertCasperPath
# ===========================================================================


class TestConvertCasperPath:
    """Test _convert with casper cluster selection (exercises the else branch)."""

    def test_casper_pbs_section(self, tmp_path, monkeypatch):
        conf = {
            "trainer": {"type": "era5"},
            "data": {"forecast_len": 0, "valid_forecast_len": 0},
            "loss": {"training_loss": "mse"},
        }
        p = tmp_path / "v1.yml"
        p.write_text(yaml.dump(conf))
        out_path = str(tmp_path / "v2.yml")

        # casper branch: prompts gpus, cpus, mem, gpu_type, queue
        answers = iter(
            [
                "y",
                "0.9999",  # EMA
                "n",  # TensorBoard
                "casper",  # cluster
                "TEST0000",  # account
                "credit-casper",  # conda
                "04:00:00",  # walltime
                "my_job",  # job_name
                "4",  # gpus
                "8",  # cpus
                "128GB",  # mem
                "a100_80gb",  # gpu_type
                "casper",  # queue
                out_path,  # output path
            ]
        )
        monkeypatch.setattr("builtins.input", lambda _: next(answers))
        args = argparse.Namespace(config=str(p), output=out_path)
        cli._convert(args)

        with open(out_path) as f:
            result = yaml.safe_load(f)
        assert result["pbs"]["queue"] == "casper"
        assert result["pbs"]["project"] == "TEST0000"

    @pytest.mark.parametrize("env_account", [None, "ENV_ACCOUNT"])
    def test_blank_account_is_omitted(self, tmp_path, monkeypatch, env_account):
        # Like `credit begin`: a blank answer leaves the key out so $PBS_ACCOUNT applies at submit time.
        if env_account:
            monkeypatch.setenv("PBS_ACCOUNT", env_account)
        else:
            monkeypatch.delenv("PBS_ACCOUNT", raising=False)
        conf = {
            "trainer": {"type": "era5"},
            "data": {"forecast_len": 0, "valid_forecast_len": 0},
            "loss": {"training_loss": "mse"},
        }
        p = tmp_path / "v1.yml"
        p.write_text(yaml.dump(conf))
        out_path = str(tmp_path / "v2.yml")
        answers = iter(["y", "0.9999", "n", "casper", "", "credit-casper", "04:00:00", "my_job"])
        # Remaining prompts (gpus, cpus, ...) take their defaults; the last one is the output path.
        monkeypatch.setattr("builtins.input", lambda _: next(answers, ""))
        cli._convert(argparse.Namespace(config=str(p), output=out_path))

        with open(out_path) as f:
            result = yaml.safe_load(f)
        assert "project" not in result["pbs"] and "account" not in result["pbs"]


# ===========================================================================
# TestInit
# ===========================================================================


class TestInit:
    """Tests for _init — uses mocked shutil.copy to avoid needing real template files."""

    def test_init_calls_copy(self, tmp_path, monkeypatch):
        import shutil

        copies = []
        monkeypatch.setattr(shutil, "copy", lambda src, dst: copies.append((src, dst)))
        out = str(tmp_path / "new_config.yml")

        # Patch exists: template exists, but output does NOT exist
        def fake_exists(p):
            return p != out

        monkeypatch.setattr(os.path, "exists", fake_exists)

        args = argparse.Namespace(grid="0.25deg", model="wxformer", output=out, force=False)
        cli._init(args)
        assert len(copies) == 1
        assert copies[0][1] == out

    def test_init_unknown_grid_exits(self, monkeypatch):
        args = argparse.Namespace(grid="99deg", model="wxformer", output="out.yml", force=False)
        with pytest.raises(SystemExit):
            cli._init(args)

    def test_init_existing_file_no_force_exits(self, tmp_path, monkeypatch):
        import shutil

        out = str(tmp_path / "existing.yml")
        (tmp_path / "existing.yml").write_text("existing")

        # template exists but output already exists → should exit
        def fake_exists(p):
            return True  # both template and output "exist"

        monkeypatch.setattr(os.path, "exists", fake_exists)
        monkeypatch.setattr(shutil, "copy", lambda src, dst: None)
        args = argparse.Namespace(grid="0.25deg", model="wxformer", output=out, force=False)
        with pytest.raises(SystemExit):
            cli._init(args)

    def test_init_force_overwrites(self, tmp_path, monkeypatch):
        import shutil

        monkeypatch.setattr(shutil, "copy", lambda src, dst: None)
        monkeypatch.setattr(os.path, "exists", lambda p: True)

        out = tmp_path / "existing.yml"
        out.write_text("old content")
        args = argparse.Namespace(grid="1deg", model="wxformer", output=str(out), force=True)
        cli._init(args)  # should not raise

    def test_init_template_not_found_exits(self, tmp_path, monkeypatch):
        """Template file is missing → exit 1 (lines 805-806)."""
        import shutil

        out = str(tmp_path / "new.yml")
        # template does NOT exist, output does not exist either
        monkeypatch.setattr(os.path, "exists", lambda p: False)
        monkeypatch.setattr(shutil, "copy", lambda src, dst: None)
        args = argparse.Namespace(grid="0.25deg", model="wxformer", output=out, force=False)
        with pytest.raises(SystemExit):
            cli._init(args)


# ===========================================================================
# TestMainDispatch
# ===========================================================================


class TestMainDispatch:
    """Test main() dispatch to individual handlers via monkeypatching."""

    def test_main_dispatches_train(self, monkeypatch, tmp_path):
        config_path = _make_minimal_conf(tmp_path)
        called = {}

        def fake_train(args):
            called["args"] = args

        import sys as _sys

        monkeypatch.setattr(_sys.modules["credit.cli._parser"], "_train", fake_train)
        monkeypatch.setattr(sys, "argv", ["credit", "train", "-c", config_path])
        main()
        assert called["args"].config == config_path

    def test_main_dispatches_rollout(self, monkeypatch, tmp_path):
        config_path = _make_minimal_conf(tmp_path)
        called = {}

        def fake_rollout(args):
            called["args"] = args

        import sys as _sys

        monkeypatch.setattr(_sys.modules["credit.cli._parser"], "_rollout", fake_rollout)
        monkeypatch.setattr(sys, "argv", ["credit", "rollout", "-c", config_path])
        main()
        assert called["args"].config == config_path

    def test_main_dispatches_submit(self, monkeypatch, tmp_path):
        config_path = _make_minimal_conf(tmp_path)
        called = {}

        def fake_submit(args):
            called["args"] = args

        import sys as _sys

        monkeypatch.setattr(_sys.modules["credit.cli._parser"], "_submit", fake_submit)
        monkeypatch.setattr(
            sys,
            "argv",
            ["credit", "submit", "--cluster", "casper", "-c", config_path],
        )
        main()
        assert called["args"].cluster == "casper"

    def test_main_dispatches_init(self, monkeypatch):
        called = {}

        def fake_init(args):
            called["args"] = args

        import sys as _sys

        monkeypatch.setattr(_sys.modules["credit.cli._parser"], "_init", fake_init)
        monkeypatch.setattr(sys, "argv", ["credit", "init", "-o", "out.yml"])
        main()
        assert called["args"].output == "out.yml"

    def test_main_dispatches_convert(self, monkeypatch, tmp_path):
        config_path = _make_minimal_conf(tmp_path)
        called = {}

        def fake_convert(args):
            called["args"] = args

        import sys as _sys

        monkeypatch.setattr(_sys.modules["credit.cli._parser"], "_convert", fake_convert)
        monkeypatch.setattr(sys, "argv", ["credit", "convert", "-c", config_path])
        main()
        assert called["args"].config == config_path

    def test_main_dispatches_ask(self, monkeypatch):
        called = {}

        def fake_ask(args):
            called["args"] = args

        import sys as _sys

        monkeypatch.setattr(_sys.modules["credit.cli._parser"], "_ask", fake_ask)
        monkeypatch.setattr(sys, "argv", ["credit", "ask", "what", "is", "credit?"])
        main()
        assert called["args"].question == ["what", "is", "credit?"]


# ===========================================================================
# TestAgentReadFileLargeFile
# ===========================================================================


class TestAgentReadFileEdgeCases:
    """Edge cases for _agent_read_file."""

    def test_expanduser_tilde(self, tmp_path, monkeypatch):
        """~ paths should be expanded, not fail."""
        # We can't test actual ~ but we can verify it doesn't crash
        result = _agent_read_file("~/non_existent_credit_test_file.txt")
        assert "not found" in result.lower() or "File not found" in result

    def test_exception_returns_error_string(self, tmp_path, monkeypatch):
        """Any unexpected exception should return an error string."""
        import pathlib

        def bad_read_text(*a, **kw):
            raise PermissionError("no read permission")

        f = tmp_path / "secret.txt"
        f.write_text("secret")
        monkeypatch.setattr(pathlib.Path, "read_text", bad_read_text)
        result = _agent_read_file(str(f))
        assert "Error" in result


# ===========================================================================
# TestAgentBashEdgeCases
# ===========================================================================


class TestAgentBashEdgeCases:
    """Additional edge cases for _agent_bash."""

    def test_exception_returns_error(self, monkeypatch):
        def raise_exc(*a, **kw):
            raise OSError("no such file")

        monkeypatch.setattr(subprocess, "run", raise_exc)
        result = _agent_bash("nonexistent_command_xyz")
        assert "Error" in result or "Blocked" in result or "error" in result.lower()

    def test_redirect_blocked(self):
        result = _agent_bash("echo hello > /tmp/out.txt")
        assert "Blocked" in result

    def test_append_redirect_blocked(self):
        result = _agent_bash("echo hello >> /tmp/out.txt")
        assert "Blocked" in result


class TestCondaEnvShared:
    """The PBS, Slurm, and CLI launchers must resolve conda envs identically."""

    def test_all_three_launchers_agree(self):
        from credit.cli._common import _resolve_torchrun as cli_resolve
        from credit.conda_env import torchrun_path
        from credit.slurm import _resolve_torchrun as slurm_resolve

        for env in ("credit", "/opt/envs/credit"):
            shared = torchrun_path(env)
            assert cli_resolve(env) == shared, env
            assert slurm_resolve(env) == shared, env

    def test_no_duplicate_inline_lookup(self):
        """The awk lookup must live only in credit/conda_env.py."""
        import pathlib

        root = pathlib.Path(__file__).resolve().parents[1] / "credit"
        offenders = [
            path.relative_to(root).as_posix()
            for path in root.rglob("*.py")
            if path.name != "conda_env.py" and "conda info --envs" in path.read_text()
        ]
        assert offenders == [], f"inline conda lookup duplicated in: {offenders}"


# ===========================================================================
# mem: auto — config-derived PBS memory requests
# ===========================================================================


def _mem_conf(train_channels=10, **trainer):
    """A config whose DataLoader estimate is exact: 1 GiB per float32 channel, one buffered batch.

    Each prognostic variable is counted in both the input and the target, so a
    DataLoader with batch size 1 holds ``2 * train_channels`` GiB.
    """
    variables = {"prognostic": {"vars_2D": [f"v{i}" for i in range(train_channels)]}}
    return {
        "trainer": {"thread_workers": 0, "valid_thread_workers": 0, **trainer},
        "model": {"image_height": 1, "image_width": 2**28},
        "data": {"source": {"ERA5": {"variables": variables}}},
    }


class TestAutoMem:
    from credit.cli._common import auto_mem, node_mem_cap_gb

    auto_mem = staticmethod(auto_mem)
    node_mem_cap_gb = staticmethod(node_mem_cap_gb)

    def test_estimate_formula(self):
        assert self.auto_mem({}, "derecho", 4) is None
        # 10 GiB per loader x 2 loaders + 4 GiB runtime, no workers; x 2 GPUs x 1.3.
        est = self.auto_mem(_mem_conf(5), "casper", 2, "a100_80gb")
        assert est.need_gb == pytest.approx((10 + 10 + 4) * 2 * 1.3)
        # 3 workers x prefetch 1: 3 + 1 buffered batches and 3 x 1 GiB of worker processes.
        workers = self.auto_mem(_mem_conf(5, skip_validation=True, thread_workers=3, prefetch_factor=1), "derecho", 1)
        assert workers.need_gb == pytest.approx((4 * 10 + 4 + 3) * 1.3)

    def test_validation_counted_only_for_train_jobs(self):
        conf = _mem_conf(5, valid_batch_size=3)
        train = self.auto_mem(conf, "derecho", 1).need_gb
        preprocess = self.auto_mem(conf, "derecho", 1, include_validation=False).need_gb
        skipped = self.auto_mem(_mem_conf(5, valid_batch_size=3, skip_validation=True), "derecho", 1).need_gb
        assert train - preprocess == pytest.approx(30 * 1.3)
        assert skipped == pytest.approx(preprocess)

    def test_never_below_site_default_and_rounded_above_it(self):
        assert self.auto_mem(_mem_conf(1), "casper", 1).mem == "64GB"
        assert self.auto_mem(_mem_conf(1), "casper", 4).mem == "512GB"
        assert self.auto_mem(_mem_conf(1), "derecho", 4).mem == "480GB"
        # (100 + 4) x 1.3 = 135.2 GB -> 160GB, above Casper's 64GB single-GPU default.
        est = self.auto_mem(_mem_conf(50, skip_validation=True), "casper", 1)
        assert (est.mem, est.exceeds_node) == ("160GB", False)

    def test_capped_at_every_eligible_node(self):
        est = self.auto_mem(_mem_conf(500), "derecho", 4)
        assert (est.mem, est.exceeds_node) == ("480GB", True)
        # Unset gpu_type with <= 4 GPUs can land on a 4x V100 / 768 GB node;
        # only the 8x V100 / 1152 GB nodes take more than 4 GPUs.
        assert self.auto_mem(_mem_conf(500), "casper", 4).mem == "704GB"
        assert self.node_mem_cap_gb("casper", None, 8) == 1088
        assert self.node_mem_cap_gb("casper", "a100_80gb", 4) == 960
        assert self.node_mem_cap_gb("casper", "a100", 1) == 352


class TestResolveAutoMem:
    def _args(self, tmp_path, conf, **kwargs):
        p = tmp_path / "config.yml"
        p.write_text(yaml.dump(conf))
        defaults = dict(
            cluster="casper",
            account=None,
            walltime=None,
            gpus=1,
            nodes=None,
            cpus=None,
            mem=None,
            queue=None,
            gpu_type=None,
            conda_env=None,
            config=str(p),
            submit_mode="train",
        )
        defaults.update(kwargs)
        return argparse.Namespace(**defaults)

    def test_pbs_precedence(self, tmp_path):
        conf = _mem_conf(50, skip_validation=True)  # auto -> 160GB on one Casper GPU
        assert _resolve_pbs_opts(self._args(tmp_path, conf), {"mem": "AUTO"}).mem == "160GB"
        assert _resolve_pbs_opts(self._args(tmp_path, conf, mem="200GB"), {"mem": "auto"}).mem == "200GB"
        # --mem auto is resolved, not passed through, and overrides a numeric pbs.mem
        assert _resolve_pbs_opts(self._args(tmp_path, conf, mem="auto"), {"mem": "100GB"}).mem == "160GB"
        # nothing to estimate from -> the Casper default
        assert _resolve_pbs_opts(self._args(tmp_path, {}), {"mem": "auto"}).mem == "64GB"

    def test_rollout_ignores_auto(self, tmp_path, monkeypatch):
        args = self._args(tmp_path, _mem_conf(50), mem="auto", submit_mode="rollout")
        assert _resolve_pbs_opts(args, {"mem": "128GB"}).mem == "128GB"

        # A config's pbs.mem: auto is sized for training, so a rollout keeps its own default.
        submit = sys.modules["credit.cli._submit"]  # credit.cli re-exports a _submit function
        assert submit._rollout_sched_cfg("casper", {"mem": "Auto"})["mem"] == "128GB"
        conf = {**_mem_conf(50), "save_loc": str(tmp_path / "save"), "pbs": {"conda": "/env", "mem": "auto"}}
        path = tmp_path / "rollout.yml"
        path.write_text(yaml.safe_dump(conf))
        cli_args = argparse.Namespace(cluster="casper", config=str(path), submit_mode="rollout", jobs=1)
        plan = submit._plan(submit._cli_request(cli_args), cli=cli_args)
        assert plan["target"]["mem"] == "128GB"

    def test_slurm_treats_auto_as_unset(self, tmp_path):
        from credit.cli._common import _SLURM_DEFAULTS
        from credit.cli._submit import _resolve_slurm_opts

        args = self._args(tmp_path, {}, mem="Auto", gpus=None)
        assert _resolve_slurm_opts(args, {"mem": "auto"}).mem == _SLURM_DEFAULTS["mem"]


class TestArcoLevels:
    from credit.cli._begin import _arco_levels

    _arco_levels = staticmethod(_arco_levels)

    def _answers(self, monkeypatch, *answers):
        it = iter(answers)
        monkeypatch.setattr("builtins.input", lambda _: next(it))

    def test_choices(self, monkeypatch):
        from credit.cli._common import _DEFAULT_LEVELS_16

        self._answers(monkeypatch, "", "WXFormer", "137, 10 50,10", "16")
        assert self._arco_levels() == list(range(1, 138))
        assert self._arco_levels() == _DEFAULT_LEVELS_16
        assert self._arco_levels() == [10, 50, 137]
        assert self._arco_levels() == [16]  # a number is a level, not a count

    def test_invalid_input_reprompts(self, monkeypatch, capsys):
        self._answers(monkeypatch, "0", "138", "ten", "1,x", " , ", "all")
        assert self._arco_levels() == list(range(1, 138))
        assert capsys.readouterr().out.count("between 1 and 137") == 5


# ===========================================================================
# Account handling for SLURM and the job plan (issue #486)
# ===========================================================================


@pytest.mark.parametrize("blank", ["", "   "])
def test_slurm_blank_cli_account_falls_through(monkeypatch, blank):
    from credit.cli._submit import _resolve_slurm_opts

    monkeypatch.setenv("SLURM_ACCOUNT", "m0000_g")
    fields = ("walltime", "gpus", "nodes", "cpus", "mem", "queue", "gpu_type", "conda_env")
    args = argparse.Namespace(cluster="perlmutter", account=blank, **dict.fromkeys(fields))
    assert _resolve_slurm_opts(args, {}).account == "m0000_g"


@pytest.mark.parametrize(
    ("scheduler", "account", "expected"),
    [
        ("pbs", "ABCD0001", "ABCD0001"),
        ("slurm", "m0000_g", "m0000_g"),
        ("slurm", None, "default allocation"),  # used to print "None"
        ("pbs", None, "<UNSET>"),
    ],
)
def test_job_plan_account_label(scheduler, account, expected):
    from credit.cli._submit import _account_label

    assert expected in _account_label(argparse.Namespace(scheduler=scheduler, account=account))

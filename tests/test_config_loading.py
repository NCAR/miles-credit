"""Tests for ``credit.config.load_config``."""

import pathlib

import pytest
import yaml

from credit.config import ConfigError, load_config

CONFIG_DIR = pathlib.Path(__file__).parent.parent / "config"
REPO_CONFIGS = sorted(CONFIG_DIR.rglob("*.yml"))


def _cfg(tmp_path, text, name="cfg.yml"):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_load_config_returns_dict_as_written(tmp_path):
    conf = load_config(_cfg(tmp_path, "save_loc: $WORK/run\ndata:\n  levels: 16\n"))
    assert conf == {"save_loc": "$WORK/run", "data": {"levels": 16}}


def test_load_config_accepts_str_path(tmp_path):
    assert load_config(str(_cfg(tmp_path, "a: 1\n"))) == {"a": 1}


def test_load_config_supports_anchors_and_merge_keys(tmp_path):
    text = "base: &b\n  lr: 0.1\ntrainer:\n  <<: *b\n  epochs: 2\n"
    assert load_config(_cfg(tmp_path, text))["trainer"] == {"lr": 0.1, "epochs": 2}


@pytest.mark.parametrize("text, kind", [("", "NoneType"), ("- a\n- b\n", "list"), ("just a string\n", "str")])
def test_load_config_rejects_non_mapping(tmp_path, text, kind):
    with pytest.raises(ConfigError, match=f"top level must be a mapping, got {kind}"):
        load_config(_cfg(tmp_path, text))


def test_load_config_refuses_python_tags(tmp_path):
    with pytest.raises(yaml.YAMLError):
        load_config(_cfg(tmp_path, "a: !!python/tuple [1, 2]\n"))


def test_load_config_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yml")


@pytest.mark.parametrize("path", REPO_CONFIGS, ids=lambda p: p.relative_to(CONFIG_DIR).as_posix())
def test_repo_configs_load_same_as_full_loader(path):
    """Moving entry points from FullLoader to safe_load must not change any shipped config."""
    with open(path) as f:
        expected = yaml.load(f, Loader=yaml.FullLoader)
    if not isinstance(expected, dict):
        pytest.skip("not a run config")
    assert load_config(path) == expected

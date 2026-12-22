"""Read a CREDIT run config from disk."""

import os

import yaml


class ConfigError(ValueError):
    """The file is valid YAML but not a usable config."""


def load_config(path: str | os.PathLike) -> dict:
    """Read a YAML run config into a dict.

    Uses ``yaml.safe_load``: plain YAML, anchors and merge keys work; ``!!python/...`` tags are refused.

    Args:
        path (str | os.PathLike): Path to the YAML file.

    Returns:
        dict: The config exactly as written in the file.

    Raises:
        OSError: If the file cannot be read.
        yaml.YAMLError: If the file is not valid YAML.
        ConfigError: If the top level of the file is not a mapping (including an empty file).
    """
    with open(path) as f:
        conf = yaml.safe_load(f)
    if not isinstance(conf, dict):
        raise ConfigError(f"{os.fspath(path)}: top level must be a mapping, got {type(conf).__name__}.")
    return conf

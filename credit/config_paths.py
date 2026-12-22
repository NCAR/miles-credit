"""Resolve relative config paths against the config file's directory,
not the current working directory.

Used by ``credit submit``, ``credit check`` and every gen2 entry point,
so a run resolves the same paths no matter where it is launched from.
"""

import os

_PATH_KEYS = (("save_loc",), ("inference", "save_forecast"), ("predict", "save_forecast"))


def resolve_path(path: str, config_path: str) -> str:
    """Expand ``~`` and ``$VARS`` in *path*; if still relative, join it to *config_path*'s directory."""
    expanded = os.path.expandvars(os.path.expanduser(path))
    if not os.path.isabs(expanded):
        expanded = os.path.join(os.path.dirname(os.path.abspath(config_path)), expanded)
    return os.path.normpath(expanded)


def _scaler_paths(node, where: str):
    """Yield ``(parent, key, where)`` for every non-empty string ``scaler_path`` under *node*."""
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
    for key, value in items:
        here = f"{where}.{key}" if where else str(key)
        if key == "scaler_path" and isinstance(value, str) and value:
            yield node, key, here
        else:
            yield from _scaler_paths(value, here)


def resolve_config_paths(conf: dict, config_path: str) -> list[tuple[str, str, str]]:
    """Make the relative paths in *conf* absolute, in place; absolute and ``$VAR``-based paths are left as written.

    Returns:
        list[tuple[str, str, str]]: ``(where, original, resolved)`` for each value that changed.
    """
    slots = []
    for keys in _PATH_KEYS:
        parent = conf
        for key in keys[:-1]:
            parent = parent.get(key) if isinstance(parent, dict) else None
        if isinstance(parent, dict) and isinstance(parent.get(keys[-1]), str) and parent[keys[-1]]:
            slots.append((parent, keys[-1], ".".join(keys)))
    slots += _scaler_paths(conf, "")

    changed = []
    for parent, key, where in slots:
        original = parent[key]
        if not os.path.isabs(os.path.expandvars(os.path.expanduser(original))):
            parent[key] = resolve_path(original, config_path)
            changed.append((where, original, parent[key]))
    return changed

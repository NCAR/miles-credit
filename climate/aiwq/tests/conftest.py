"""Make ``scripts/fetch_aiwq_obs.py`` importable in tests as ``scripts_fetch`` (it is a standalone script)."""

import importlib.util
import sys
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "scripts" / "fetch_aiwq_obs.py"
_spec = importlib.util.spec_from_file_location("scripts_fetch", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
sys.modules["scripts_fetch"] = _module

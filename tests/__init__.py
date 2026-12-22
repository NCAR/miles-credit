"""CREDIT test suite.

Layout: ``unit/`` (unit and component tests, the default ``pytest`` target), ``e2e/`` (end-to-end runs,
each driven by its own CI workflow), ``hpc_manual/`` (multi-GPU/HPC tests run by hand) and ``data/``
(test data shared by all of them).

Tests locate files through the constants below rather than by counting directories up from their own path.
"""

from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
DATA_DIR = TESTS_DIR / "data"

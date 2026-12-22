import sys

import pytest


def pytest_sessionfinish(session, exitstatus):
    """Close huggingface_hub's HTTP client while pytest's output streams are still open.

    huggingface_hub closes it in an atexit hook, which runs after pytest has closed its
    streams; the HTTP library's debug logging then prints "--- Logging error ---" blocks
    at exit. Closing it here leaves the atexit hook nothing to do.
    """
    hf = sys.modules.get("huggingface_hub")  # only if a test imported it
    if hf is not None and hasattr(hf, "close_session"):
        hf.close_session()


@pytest.fixture(autouse=True)
def _pbs_account(monkeypatch):
    """Give every test a PBS account and no SLURM account; credit has no built-in fallback (issue #486).

    Tests that exercise the missing-account path delete it with ``monkeypatch.delenv``.
    """
    monkeypatch.setenv("PBS_ACCOUNT", "TEST0000")
    # A developer's exported $SLURM_ACCOUNT (e.g. on NERSC) would otherwise leak into SLURM script tests.
    monkeypatch.delenv("SLURM_ACCOUNT", raising=False)

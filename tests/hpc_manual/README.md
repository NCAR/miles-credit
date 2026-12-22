# Manual tests

Tests in this directory are **not** collected or run by GitHub CI. They require
resources the CI runners do not have: multiple GPUs, MPI/NCCL, HPC schedulers
(PBS on Casper/Derecho), or large shared datasets on `/glade`.

Plain `pytest` does not collect them (`testpaths` in `pyproject.toml` covers only
`tests/unit/`). Run them by hand on the appropriate cluster.

Tests that can run on a CPU or a single GPU belong in `tests/unit/` and check for a
GPU at runtime (see issue #270); this directory is for tests that need a special
launcher (`torchrun`, PBS).

## Layout

- `domain_parallel/` — NCCL domain-parallel tests, run with
  `torchrun --nproc-per-node 2 tests/hpc_manual/domain_parallel/<file>.py` on a multi-GPU node.
- `gen2_parallelism/` — gen2 (V2) parallelism smoke matrix: FSDP2, domain, tensor,
  DDP and their combinations. Submitted with `qsub` on Derecho. See its own README.

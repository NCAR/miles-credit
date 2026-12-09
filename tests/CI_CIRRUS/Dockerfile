# CREDIT CI base image (CIRRUS).
#
# Contains only what a user sets up before installing CREDIT: OS packages, Python, uv,
# and ESMF/esmpy (needed by xesmf for GFS regridding; not installable from PyPI).
# CREDIT itself and its Python dependencies are installed fresh from the PR checkout
# in each CI run, the way a user would (see docs/source/quickstart.md).
#
# The CUDA base image sets the environment variables the NVIDIA container runtime uses to
# expose the host's GPU driver; PyTorch wheels bring their own CUDA libraries.
FROM nvidia/cuda:12.9.1-base-ubuntu24.04

ARG MINIFORGE_VERSION=25.3.0-3
ARG DEBIAN_FRONTEND=noninteractive

# CONDA_PREFIX marks the credit env as active, so `uv pip install` targets it
# without `conda activate` / `conda run`.
# PYTHONUNBUFFERED makes Python output appear in CI logs as it happens.
ENV CONDA_PREFIX=/opt/conda/envs/credit \
    PATH=/opt/conda/envs/credit/bin:/opt/conda/bin:$PATH \
    PYTHONUNBUFFERED=1

# curl: download Miniforge. git: actions/checkout clones with it, and setuptools-scm
# reads CREDIT's version from the git history.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/miniforge.sh \
        https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-Linux-x86_64.sh \
    && bash /tmp/miniforge.sh -b -p /opt/conda \
    && rm /tmp/miniforge.sh

RUN conda create -n credit -y python=3.13 uv esmf esmpy \
    && conda clean -afy

# METL training image for CHTC. Build from the repo root; see chtc/README.md.
# The PyPI CUDA 13.0 torch wheels in uv.lock bundle the CUDA libraries they need, so no CUDA
# base image is required. The host normally supplies the NVIDIA driver libraries; the image
# also carries CUDA forward-compatibility libcuda and (arm64) NVML for hosts that do not.
ARG BASE=ghcr.io/astral-sh/uv:0.13.5-python3.12-trixie-slim@sha256:9b8477a5f2e2f96fa99eaecb7680c1c4c9f527926430f3b630bfb2c3641f8f20
ARG NVML_VERSION=580.159.03

# The full PDB set lives in metl-pub, not this repo.
FROM ${BASE} AS pdbs
ARG METL_PUB_REF=c4770057a594271ecd6f3e906ecf7945b1d80eb4
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN git init -q /metl-pub \
    && git -C /metl-pub remote add origin https://github.com/gitter-lab/metl-pub \
    && git -C /metl-pub sparse-checkout set data/pdb_files \
    && git -C /metl-pub fetch -q --depth 1 --filter=blob:none origin "${METL_PUB_REF}" \
    && git -C /metl-pub checkout -q FETCH_HEAD

# CUDA forward-compatibility driver libraries (libcuda), for execute nodes that pass GPU
# devices into the container without mounting the host's driver libraries (e.g. dgx-spark1).
# 595.58.03 is the version NGC PyTorch 26.04 ships; it runs on the Sparks' 580 kernel driver.
FROM ${BASE} AS cuda-compat-amd64
ADD --checksum=sha256:2015b2134052d2c2c9a8c498a0f5dd7c996519a8fa6baf1a9b0aa2aa69870065 \
    https://developer.download.nvidia.com/compute/cuda/repos/debian13/x86_64/cuda-compat-13-2_595.58.03-1_amd64.deb \
    /tmp/cuda-compat.deb

FROM ${BASE} AS cuda-compat-arm64
ADD --checksum=sha256:046752ccb4d504badf0e3d3f1d1776849b38c18a4410b0b9237ca45386935286 \
    https://developer.download.nvidia.com/compute/cuda/repos/debian13/sbsa/cuda-compat-13-2_595.58.03-1_arm64.deb \
    /tmp/cuda-compat.deb

FROM cuda-compat-${TARGETARCH} AS cuda-compat
RUN dpkg-deb -x /tmp/cuda-compat.deb /extract

# NVML (libnvidia-ml), which NCCL requires, for the same hosts. Unlike libcuda it has no
# forward-compatible build: it must match the kernel driver exactly, here the Sparks' 580.159.03.
# Only the Sparks (arm64) need it, so amd64 images get an empty directory.
FROM ${BASE} AS nvml-amd64
RUN mkdir -p /extract/nvml

FROM ${BASE} AS nvml-arm64
ARG NVML_VERSION
ADD --checksum=sha256:ff5c320d4205afccdf500256b648deb743f68bfbd79c7bb557bc8990546b66c2 \
    https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/sbsa/libnvidia-compute-580_580.159.03-1ubuntu1_arm64.deb \
    /tmp/libnvidia-compute.deb
RUN dpkg-deb -x /tmp/libnvidia-compute.deb /tmp/driver \
    && mkdir -p /extract/nvml \
    && cp -P /tmp/driver/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1 \
        "/tmp/driver/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.${NVML_VERSION}" /extract/nvml/

FROM nvml-${TARGETARCH} AS nvml

FROM ${BASE}
ARG GIT_SHA=unknown
ARG NVML_VERSION

LABEL org.opencontainers.image.source="https://github.com/iross/metl" \
      org.opencontainers.image.revision="${GIT_SHA}"

ENV UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/opt/venv/bin:$PATH

WORKDIR /workspace/metl

# Dependencies first so this layer is reused across code changes.
RUN --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    uv sync --frozen --no-install-project

COPY --from=cuda-compat /extract/usr/local/cuda-13.2/compat /usr/local/cuda-13.2/compat
COPY --from=nvml /extract/nvml /usr/local/nvidia-ml
ENV METL_NVML_VERSION="${NVML_VERSION}"
COPY chtc/cuda_compat_entrypoint.sh /usr/local/bin/cuda_compat_entrypoint.sh

COPY . .
COPY --from=pdbs /metl-pub/data/pdb_files/*.pdb data/pdb_files/

ENV METL_GIT_SHA="${GIT_SHA}"

ENTRYPOINT ["/usr/local/bin/cuda_compat_entrypoint.sh"]
CMD ["/bin/bash"]

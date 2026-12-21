# syntax=docker/dockerfile:1.7
# Multi-target zero-PyTorch container for the Aither Model Family
# (AitherCore-3B/8B/14B, AitherBits-4B, AitherZeal-35B) on awzeal-core.
#
# Targets:
#   - cuda (default): NVIDIA Turing/Ampere/Ada/Hopper/Blackwell (sm_75..sm_120)
#   - cpu:            Portable AVX2 x86-64 / NEON ARM64 CPU-only image
#
# Usage:
#   docker run --rm --gpus all -p 8000:8000 -v aithercore-models:/models ghcr.io/aitherium/aithercore:latest
#   docker run --rm -p 8000:8000 -e MODEL=3b -v aithercore-models:/models ghcr.io/aitherium/aithercore:cpu

ARG CUDA_ARCHS="75 80 86 89 90 120"

# ── Stage 1a: CPU builder ────────────────────────────────────────────────────
FROM ubuntu:24.04 AS build-cpu
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
      build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Makefile ./
COPY src ./src
COPY tests ./tests
RUN make build/libawzeal_bonsai.so build/bz_cli build/awzeal-bench \
    && install -d /opt/awzeal/out-bonsai \
    && install -m 0755 build/libawzeal_bonsai.so build/bz_cli build/awzeal-bench /opt/awzeal/out-bonsai/
COPY python ./python
RUN install -m 0644 python/*.py /opt/awzeal/ \
    && chmod 0755 /opt/awzeal/aithercore_docker_entrypoint.py

# ── Target: cpu ──────────────────────────────────────────────────────────────
FROM ubuntu:24.04 AS cpu
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    AWZEAL_PREFIX=/opt/awzeal \
    MODELS_DIR=/models \
    MODEL=8b \
    HOST=0.0.0.0 \
    PORT=8000 \
    CTX=auto \
    KV_QUANT=tq2 \
    SLOTS=1
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 python3 python3-pip \
    && pip3 install --no-cache-dir --break-system-packages "numpy>=1.26" "huggingface_hub>=0.25" \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /models
COPY --from=build-cpu /opt/awzeal /opt/awzeal
RUN python3 /opt/awzeal/aithercore_docker_entrypoint.py --smoke-test
EXPOSE 8000
VOLUME ["/models"]
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/health" || exit 1
LABEL org.opencontainers.image.source="https://github.com/Aitherium/awzeal-core" \
      org.opencontainers.image.description="AitherCore (3B/8B/14B) zero-PyTorch inference server on awzeal-core (CPU)" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"
ENTRYPOINT ["python3", "/opt/awzeal/aithercore_docker_entrypoint.py"]

# ── Stage 1b: CUDA builder (Turing..Blackwell sm_75..sm_120) ─────────────────
FROM nvidia/cuda:12.8.0-devel-ubuntu24.04 AS build-cuda
ARG CUDA_ARCHS
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
      build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY Makefile ./
COPY src ./src
COPY tests ./tests
RUN make build/libawzeal_bonsai.so build/libawzeal_cuda.so build/libawzeal_qwen4_v2.so build/libawzeal_ple_cache.so build/bz_cli build/awzeal-bench \
      CUDA_ARCHS="${CUDA_ARCHS}" \
    && install -d /opt/awzeal/out-bonsai \
    && install -m 0755 build/libawzeal_bonsai.so build/libawzeal_cuda.so build/libawzeal_qwen4_v2.so build/libawzeal_ple_cache.so build/bz_cli build/awzeal-bench /opt/awzeal/out-bonsai/
COPY python ./python
RUN install -m 0644 python/*.py /opt/awzeal/ \
    && chmod 0755 /opt/awzeal/aithercore_docker_entrypoint.py

# ── Target: cuda (default) ───────────────────────────────────────────────────
FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04 AS cuda
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    AWZEAL_PREFIX=/opt/awzeal \
    MODELS_DIR=/models \
    MODEL=8b \
    HOST=0.0.0.0 \
    PORT=8000 \
    CTX=auto \
    KV_QUANT=tq2 \
    SLOTS=1 \
    GPU_PERMILLE=1000
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 python3 python3-pip \
    && pip3 install --no-cache-dir --break-system-packages "numpy>=1.26" "huggingface_hub>=0.25" \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /models
COPY --from=build-cuda /opt/awzeal /opt/awzeal
RUN ldd /opt/awzeal/out-bonsai/libawzeal_cuda.so && ! ldd /opt/awzeal/out-bonsai/libawzeal_cuda.so | grep "not found" \
    && ldd /opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so && ! ldd /opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so | grep "not found" \
    && python3 /opt/awzeal/aithercore_docker_entrypoint.py --smoke-test
EXPOSE 8000
VOLUME ["/models"]
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD curl -fsS "http://127.0.0.1:${PORT}/health" || exit 1
LABEL org.opencontainers.image.source="https://github.com/Aitherium/awzeal-core" \
      org.opencontainers.image.description="AitherCore (3B/8B/14B) zero-PyTorch NVIDIA CUDA inference server on awzeal-core (sm_75..sm_120)" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"
ENTRYPOINT ["python3", "/opt/awzeal/aithercore_docker_entrypoint.py"]

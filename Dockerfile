# syntax=docker/dockerfile:1.7
# Multi-target zero-PyTorch container for the Aither Model Family
# (AitherCore-3B/8B/14B, AitherBits-4B, AitherZeal-35B) on awzeal-core.
#
# Targets:
#   - cuda (default): NVIDIA Turing/Ampere/Ada/Hopper/Blackwell/GB10 (sm_75..sm_121)
#   - cpu:            Portable AVX2 x86-64 / NEON ARM64 CPU-only image
#   - awzeal-d-cpu:   Rust awzeal-d daemon + CPU libawzeal_bonsai.so
#   - awzeal-d-cuda:  Rust awzeal-d daemon + CUDA libs (sm_75..sm_121) + libawzeal_3fs_kv.so
#   - awzeal-plane1:  Zero-PyTorch Plane-1 media/voice cartridge server (awzeal_plane1_serve.py)
#
# Usage:
#   docker run --rm --gpus all -p 8000:8000 -v aithercore-models:/models ghcr.io/aitherium/aithercore:latest
#   docker run --rm -p 8000:8000 -e MODEL=3b -v aithercore-models:/models ghcr.io/aitherium/aithercore:cpu

ARG CUDA_ARCHS="75 80 86 89 90 120 121"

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
RUN make build/libawzeal_bonsai.so build/libawzeal_ple_cache.so build/bz_cli build/awzeal-bench \
    && install -d /opt/awzeal/out-bonsai \
    && install -m 0755 build/libawzeal_bonsai.so build/libawzeal_ple_cache.so build/bz_cli build/awzeal-bench /opt/awzeal/out-bonsai/
COPY python ./python
RUN install -m 0644 python/*.py /opt/awzeal/ \
    && chmod 0755 /opt/awzeal/aithercore_docker_entrypoint.py /opt/awzeal/awzeal_plane1_serve.py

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

# ── Stage 1b: CUDA builder (Turing..Blackwell/GB10 sm_75..sm_121) ────────────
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
    && (make build/libawzeal_3fs_kv.so || true) \
    && install -d /opt/awzeal/out-bonsai \
    && install -m 0755 build/libawzeal_bonsai.so build/libawzeal_cuda.so build/libawzeal_qwen4_v2.so build/libawzeal_ple_cache.so build/bz_cli build/awzeal-bench /opt/awzeal/out-bonsai/ \
    && if [ -f build/libawzeal_3fs_kv.so ]; then install -m 0755 build/libawzeal_3fs_kv.so /opt/awzeal/out-bonsai/; fi
COPY python ./python
RUN install -m 0644 python/*.py /opt/awzeal/ \
    && chmod 0755 /opt/awzeal/aithercore_docker_entrypoint.py /opt/awzeal/awzeal_plane1_serve.py

# ── Stage 1c: Rust awzeal-d builder ──────────────────────────────────────────
FROM rust:1.85-bookworm AS build-rust
WORKDIR /src/rust/awzeal-d
COPY rust/awzeal-d ./
RUN cargo build --release --bin awzeal-d

# ── Target: awzeal-d-cpu ─────────────────────────────────────────────────────
FROM ubuntu:24.04 AS awzeal-d-cpu
ENV DEBIAN_FRONTEND=noninteractive \
    AWZEAL_PREFIX=/opt/awzeal \
    AWZEAL_LIB_DIR=/opt/awzeal/out-bonsai
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /models /opt/awzeal/out-bonsai
COPY --from=build-cpu /opt/awzeal/out-bonsai /opt/awzeal/out-bonsai
COPY --from=build-rust /src/rust/awzeal-d/target/release/awzeal-d /usr/local/bin/awzeal-d
RUN /usr/local/bin/awzeal-d --help >/dev/null
EXPOSE 8126
VOLUME ["/models"]
LABEL org.opencontainers.image.source="https://github.com/Aitherium/awzeal-core" \
      org.opencontainers.image.description="awzeal-d Rust inference daemon (CPU)" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"
ENTRYPOINT ["/usr/local/bin/awzeal-d"]

# ── Target: awzeal-d-cuda ────────────────────────────────────────────────────
FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04 AS awzeal-d-cuda
ENV DEBIAN_FRONTEND=noninteractive \
    AWZEAL_PREFIX=/opt/awzeal \
    AWZEAL_LIB_DIR=/opt/awzeal/out-bonsai
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /models /opt/awzeal/out-bonsai
COPY --from=build-cuda /opt/awzeal/out-bonsai /opt/awzeal/out-bonsai
COPY --from=build-rust /src/rust/awzeal-d/target/release/awzeal-d /usr/local/bin/awzeal-d
RUN /usr/local/bin/awzeal-d --help >/dev/null
EXPOSE 8126
VOLUME ["/models"]
LABEL org.opencontainers.image.source="https://github.com/Aitherium/awzeal-core" \
      org.opencontainers.image.description="awzeal-d Rust inference daemon (NVIDIA CUDA sm_75..sm_121)" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"
ENTRYPOINT ["/usr/local/bin/awzeal-d"]

# ── Target: awzeal-plane1 ────────────────────────────────────────────────────
FROM nvidia/cuda:12.8.0-runtime-ubuntu24.04 AS awzeal-plane1
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    AWZEAL_PREFIX=/opt/awzeal \
    AWZEAL_OUT_BONSAI_DIR=/opt/awzeal/out-bonsai \
    AWZEAL_PLAN_CACHE_DIR=/var/cache/awzeal/plans \
    AWZEAL_HOST=127.0.0.1 \
    AWZEAL_PORT=8098
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 python3 python3-pip \
    && pip3 install --no-cache-dir --break-system-packages "numpy>=1.26" "pillow>=10.0" \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/cache/awzeal/plans
COPY --from=build-cuda /opt/awzeal /opt/awzeal
RUN python3 /opt/awzeal/awzeal_plane1_serve.py --smoke-test >/dev/null
EXPOSE 8098
VOLUME ["/var/cache/awzeal/plans"]
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
  CMD curl -fsS "http://127.0.0.1:${AWZEAL_PORT}/health" || exit 1
LABEL org.opencontainers.image.source="https://github.com/Aitherium/awzeal-core" \
      org.opencontainers.image.description="awzeal-plane1 zero-PyTorch media/voice inference server" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"
ENTRYPOINT ["python3", "/opt/awzeal/awzeal_plane1_serve.py"]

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
      org.opencontainers.image.description="AitherCore (3B/8B/14B) zero-PyTorch NVIDIA CUDA inference server on awzeal-core (sm_75..sm_121)" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"
ENTRYPOINT ["python3", "/opt/awzeal/aithercore_docker_entrypoint.py"]

# ── Target: rocm (zero-PyTorch AMD ROCm/HIP gfx1100;gfx1151;gfx1201) ─────────
FROM rocm/dev-ubuntu-24.04:6.3.2 AS build-rocm
ENV DEBIAN_FRONTEND=noninteractive
ARG ROCM_ARCHS="gfx1100;gfx1151;gfx1201"
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates pkg-config \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . /src
RUN mkdir -p /opt/awzeal/out-bonsai \
    && if [ -f Makefile ]; then make hip GPU_TARGETS="${ROCM_ARCHS}" || make portable; fi \
    && cp -a python/*.py /opt/awzeal/ 2>/dev/null || true \
    && cp -a out-bonsai/*.so /opt/awzeal/out-bonsai/ 2>/dev/null || true

FROM rocm/dev-ubuntu-24.04:6.3.2 AS rocm
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 AWZEAL_BACKEND=hip PORT=8000 HOST=0.0.0.0
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 python3 \
    && rm -rf /var/lib/apt/lists/* && mkdir -p /models
COPY --from=build-rocm /opt/awzeal /opt/awzeal
EXPOSE 8000
VOLUME ["/models"]
LABEL org.opencontainers.image.source="https://github.com/Aitherium/awzeal-core" \
      org.opencontainers.image.description="awzeal-core zero-PyTorch AMD ROCm/HIP inference server" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"
ENTRYPOINT ["python3", "/opt/awzeal/aithercore_docker_entrypoint.py"]

# ── Target: vulkan (zero-PyTorch cross-vendor Vulkan GPU runtime) ────────────
FROM ubuntu:24.04 AS build-vulkan
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
      build-essential cmake git ca-certificates libvulkan-dev glslang-tools pkg-config \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . /src
RUN mkdir -p /opt/awzeal/out-bonsai \
    && if [ -f Makefile ]; then make vulkan || make portable; fi \
    && cp -a python/*.py /opt/awzeal/ 2>/dev/null || true \
    && cp -a out-bonsai/*.so /opt/awzeal/out-bonsai/ 2>/dev/null || true

FROM ubuntu:24.04 AS vulkan
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 AWZEAL_BACKEND=vulkan PORT=8000 HOST=0.0.0.0
RUN apt-get update -qq && apt-get install -y --no-install-recommends \
      ca-certificates curl libgomp1 libvulkan1 mesa-vulkan-drivers python3 \
    && rm -rf /var/lib/apt/lists/* && mkdir -p /models
COPY --from=build-vulkan /opt/awzeal /opt/awzeal
EXPOSE 8000
VOLUME ["/models"]
LABEL org.opencontainers.image.source="https://github.com/Aitherium/awzeal-core" \
      org.opencontainers.image.description="awzeal-core zero-PyTorch cross-vendor Vulkan inference server" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later"
ENTRYPOINT ["python3", "/opt/awzeal/aithercore_docker_entrypoint.py"]


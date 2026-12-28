# awzeal — zero-PyTorch C/CUDA inference engine (AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial)
#
#   make cpu                          portable C core + bench CLI + nitrous (no CUDA needed)
#   make macos-arm64                  macOS Apple Silicon NEON SDOT + MoltenVK .dylib + CLIs
#   make cuda CUDA_ARCHS="120"        cuBLAS-only GPU libraries for RTX 5090 / RTX PRO 6000 (sm_120)
#   make cuda CUDA_ARCHS="121"        ... for NVIDIA GB10 / DGX Spark (sm_121, aarch64)
#   make cuda CUDA_ARCHS="89 120 121" fat binary (Ada + Blackwell + GB10)
#   make trt  TRT_INC=... TRT_LIB=... TensorRT-backed modality engines (user-supplied TensorRT 10.x)
#   make install PREFIX=/opt/awzeal   copy libs to $(PREFIX)/out-bonsai and python/ to $(PREFIX)
#
# The Python servers default to PREFIX=/opt/awzeal; every path is overridable by CLI flag or env.

CC        ?= gcc
NVCC      ?= nvcc
CUDA_ARCHS ?= 120
PREFIX    ?= /opt/awzeal
BUILD     ?= build
TRT_INC   ?= /usr/include/x86_64-linux-gnu
TRT_LIB   ?= /usr/lib/x86_64-linux-gnu
TRT_LDLIB ?= -lnvinfer        # pip wheel (tensorrt_cu12_libs) ships only libnvinfer.so.10: use -l:libnvinfer.so.10

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),x86_64)
  CPU_ISA ?= -mavx2 -mfma -mf16c
else ifeq ($(UNAME_S),Darwin)
  CPU_ISA ?= -mcpu=apple-m1
else
  CPU_ISA ?= -mcpu=native
endif

ifeq ($(UNAME_S),Darwin)
  SHLIB_EXT      := dylib
  RPATH_ORIGIN   := -Wl,-rpath,@loader_path
  LIBOMP_PREFIX  ?= $(shell brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)
  ifneq ($(wildcard $(LIBOMP_PREFIX)/include/omp.h),)
    OMP_CFLAGS   ?= -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
    OMP_LDFLAGS  ?= -L$(LIBOMP_PREFIX)/lib -lomp -Wl,-rpath,$(LIBOMP_PREFIX)/lib
  else
    OMP_CFLAGS   ?=
    OMP_LDFLAGS  ?=
  endif
  SHLIB_CMD      = -dynamiclib -Wl,-install_name,@rpath/$(notdir $@)
else
  SHLIB_EXT      := so
  RPATH_ORIGIN   := -Wl,-rpath,'$$ORIGIN'
  OMP_CFLAGS     ?= -fopenmp
  OMP_LDFLAGS    ?= -fopenmp
  SHLIB_CMD      = -shared
endif

CFLAGS_CORE := -O3 -fPIC $(CPU_ISA) -Wall -Wno-unused-function -Isrc
CFLAGS_CLI  := -O3 -Wall -Isrc
GENCODE     := $(foreach a,$(CUDA_ARCHS),-gencode arch=compute_$(a),code=sm_$(a))
NVCC_FLAGS  := -O3 -shared -Xcompiler -fPIC $(GENCODE) -Isrc -Isrc/cuda

# cuBLAS-only CUDA libraries (no TensorRT)
CUDA_LIBS := cuda embed whisper phoneme chatterbox_t3 qwen4_gguf qwen4_moe qwen4_v2 deepseek_v4 stillness
# TensorRT-runtime libraries (engine plans are built by tools/export_*_trt.py)
TRT_LIBS  := a2f acestep act bio chatterbox_s3gen codec doc flow gnn guard kimodo kokoro mcts \
             rerank sana seg spatial stems tabular ts worldengine worldmodel_trt

.PHONY: all cpu arm64-cpu macos-arm64 nemochonk superintelligence cuda vulkan vulkan-moe hip trt stillness-cpu stillness-cuda install clean check-tree
all: cpu cuda

cpu: $(BUILD)/libawzeal_bonsai.$(SHLIB_EXT) $(BUILD)/awzeal-bench $(BUILD)/bz_cli $(BUILD)/libawzeal_nitrous.$(SHLIB_EXT) $(BUILD)/libawzeal_ple_cache.$(SHLIB_EXT) $(BUILD)/libawzeal_3fs_kv.$(SHLIB_EXT) $(BUILD)/libawzeal_deepseek_v4_arm64.$(SHLIB_EXT) $(BUILD)/test_arm64_ptq1_parity nemochonk superintelligence $(BUILD)/libawzeal_stillness_cpu.$(SHLIB_EXT) $(BUILD)/test_stillness_parity_cpu

nemochonk: $(BUILD)/libawzeal_nemochonk.$(SHLIB_EXT) $(BUILD)/awzeal-nemochonk $(BUILD)/test_nemochonk

superintelligence: $(BUILD)/libawzeal_superintelligence.$(SHLIB_EXT)

stillness-cpu: $(BUILD)/libawzeal_stillness_cpu.$(SHLIB_EXT) $(BUILD)/test_stillness_parity_cpu

stillness-cuda: $(BUILD)/libawzeal_stillness.so $(BUILD)/test_stillness_parity

arm64-cpu: $(BUILD)/libawzeal_bonsai.$(SHLIB_EXT) $(BUILD)/libawzeal_3fs_kv.$(SHLIB_EXT) $(BUILD)/libawzeal_deepseek_v4_arm64.$(SHLIB_EXT) $(BUILD)/test_arm64_ptq1_parity

macos-arm64: cpu vulkan

vulkan: $(BUILD)/libawzeal_vulkan.$(SHLIB_EXT) $(BUILD)/libawzeal_qwen4_vulkan.$(SHLIB_EXT)

vulkan-moe: $(BUILD)/libawzeal_qwen4_vulkan.$(SHLIB_EXT)

hip: $(BUILD)/libawzeal_hip.so $(BUILD)/libawzeal_qwen4_v2_hip.so

cuda: $(foreach l,$(CUDA_LIBS),$(BUILD)/libawzeal_$(l).so)

trt: $(foreach l,$(TRT_LIBS),$(BUILD)/libawzeal_$(l).so)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/libawzeal_bonsai.$(SHLIB_EXT): src/portable/bonsai.c src/portable/bonsai.h src/portable/unicode_flags.h | $(BUILD)
	$(CC) $(CFLAGS_CORE) $(SHLIB_CMD) -o $@ src/portable/bonsai.c -lm

$(BUILD)/awzeal-bench: src/cli/awzeal_bench.c $(BUILD)/libawzeal_bonsai.$(SHLIB_EXT) | $(BUILD)
	$(CC) $(CFLAGS_CLI) -o $@ src/cli/awzeal_bench.c -L$(BUILD) -lawzeal_bonsai $(RPATH_ORIGIN) -ldl -lm -lpthread

# bz_cli: greedy smoke test + batch=1 timing; dlopens libawzeal_bonsai.{so,dylib} (+ optional GPU backend)
#   build/bz_cli build/libawzeal_bonsai.so model.gguf "prompt" [n_gen] [threads] [cuda.so|-] [ctx] [think]
$(BUILD)/bz_cli: src/cli/bz_cli.c | $(BUILD)
	$(CC) $(CFLAGS_CLI) -o $@ $< -ldl -lpthread -lm

$(BUILD)/libawzeal_nitrous.$(SHLIB_EXT): src/nitrous/awzeal_nitrous.c | $(BUILD)
	$(CC) -O3 -fPIC $(SHLIB_CMD) -Wall -o $@ $< -lm

$(BUILD)/libawzeal_ple_cache.$(SHLIB_EXT): src/ple/awzeal_ple_cache.c | $(BUILD)
	$(CC) -O3 -pthread $(SHLIB_CMD) -fPIC -Wall -Wextra -o $@ src/ple/awzeal_ple_cache.c -lm

# 3FS-compatible Chunk KV Engine (raw io_uring + O_DIRECT + ReadBinPacker + ChunkFooter + RS(k,m) EC + USRBIO)
$(BUILD)/libawzeal_3fs_kv.$(SHLIB_EXT): src/kvstore/awzeal_3fs_ec.c src/kvstore/awzeal_3fs_kv.c src/kvstore/awzeal_3fs_usrbio.c \
                                        src/kvstore/awzeal_3fs_ec.h src/kvstore/awzeal_3fs_kv.h src/kvstore/awzeal_3fs_usrbio.h | $(BUILD)
	$(CC) -O3 $(CPU_ISA) -pthread $(SHLIB_CMD) -fPIC -Wall -Wextra -Isrc/kvstore -o $@ \
	  src/kvstore/awzeal_3fs_ec.c src/kvstore/awzeal_3fs_kv.c src/kvstore/awzeal_3fs_usrbio.c -ldl -lm

# Native ARM64 NEON SDOT + 4-row-tiled + fused-barrier MoE CPU engine (Graviton 5 / Spark / Apple Silicon)
$(BUILD)/libawzeal_deepseek_v4_arm64.$(SHLIB_EXT): src/cpu/awzeal_dsv4_arm64.c src/cpu/awzeal_dsv4_arm64.h | $(BUILD)
	$(CC) $(CFLAGS_CORE) $(OMP_CFLAGS) $(SHLIB_CMD) -o $@ src/cpu/awzeal_dsv4_arm64.c $(OMP_LDFLAGS) -lm

$(BUILD)/test_arm64_ptq1_parity: tests/test_arm64_ptq1_parity.c $(BUILD)/libawzeal_deepseek_v4_arm64.$(SHLIB_EXT) | $(BUILD)
	$(CC) $(CFLAGS_CLI) $(OMP_CFLAGS) -o $@ tests/test_arm64_ptq1_parity.c -L$(BUILD) -lawzeal_deepseek_v4_arm64 $(RPATH_ORIGIN) $(OMP_LDFLAGS) -lm

# Native nemochonk (Mistral 5 MoE / AitherGale-95B) CPU engine with TYPE_LB2_BIN v3 Hadamard H_128 support
$(BUILD)/libawzeal_nemochonk.$(SHLIB_EXT): src/cpu/awzeal_nemochonk.c src/cpu/awzeal_nemochonk.h src/portable/unicode_flags.h | $(BUILD)
	$(CC) $(CFLAGS_CORE) -Wextra $(OMP_CFLAGS) $(SHLIB_CMD) -o $@ src/cpu/awzeal_nemochonk.c $(OMP_LDFLAGS) -lm

$(BUILD)/awzeal-nemochonk: src/cli/awzeal_nemochonk_cli.c $(BUILD)/libawzeal_nemochonk.$(SHLIB_EXT) | $(BUILD)
	$(CC) $(CFLAGS_CLI) -Wextra -o $@ src/cli/awzeal_nemochonk_cli.c -L$(BUILD) -lawzeal_nemochonk $(RPATH_ORIGIN) -lm

$(BUILD)/test_nemochonk: tests/test_nemochonk.c $(BUILD)/libawzeal_nemochonk.$(SHLIB_EXT) | $(BUILD)
	$(CC) $(CFLAGS_CLI) -Wextra -o $@ tests/test_nemochonk.c -L$(BUILD) -lawzeal_nemochonk $(RPATH_ORIGIN) -lm

# Native CPU engine for `superintelligence` (Superintelligence-1..3; fail-closed on mhc_streams > 0)
$(BUILD)/libawzeal_superintelligence.$(SHLIB_EXT): src/cpu/awzeal_superintelligence.c src/cpu/awzeal_superintelligence.h | $(BUILD)
	$(CC) $(CFLAGS_CORE) -Wextra $(OMP_CFLAGS) $(SHLIB_CMD) -o $@ src/cpu/awzeal_superintelligence.c $(OMP_LDFLAGS) -lm

# Anima Stillness (Level 2 Latent Recurrent-Depth Bridge + Coupled JEPA Energy/Halting Head)
$(BUILD)/libawzeal_stillness_cpu.$(SHLIB_EXT): src/stillness/awzeal_stillness.c src/stillness/awzeal_stillness.h \
                                               src/stillness/awzeal_stillness_gguf.h src/stillness/awzeal_stillness_internal.h | $(BUILD)
	$(CC) -O3 -fPIC $(CPU_ISA) -Wall -Wextra -Isrc -Isrc/stillness $(SHLIB_CMD) -o $@ src/stillness/awzeal_stillness.c -lm

$(BUILD)/test_stillness_parity_cpu: tests/stillness/test_stillness_parity.c $(BUILD)/libawzeal_stillness_cpu.$(SHLIB_EXT) | $(BUILD)
	$(CC) -O3 -Wall -Wextra -Isrc -o $@ tests/stillness/test_stillness_parity.c -L$(BUILD) -lawzeal_stillness_cpu $(RPATH_ORIGIN) -lm

# Zero-SDK Vulkan 1.1+ Compute backend (dlopens libvulkan/libMoltenVK at runtime; AMD/Intel/Apple/NVIDIA)
$(BUILD)/libawzeal_vulkan.$(SHLIB_EXT): src/vulkan/awzeal_vulkan_hooks.c src/vulkan/vk_min.h src/vulkan/awzeal_matmul_spv.h src/portable/bonsai.h | $(BUILD)
	$(CC) -O3 -fPIC $(SHLIB_CMD) -Wall -Wextra -Isrc -o $@ src/vulkan/awzeal_vulkan_hooks.c -ldl -lm

# Zero-SDK Vulkan 1.1+ MoE Compute backend for AitherZeal-35B / Qwen4-35B-A3B (PTQ1_0 / PQ2_0 / Q8_0 + Eq. 4 router)
$(BUILD)/libawzeal_qwen4_vulkan.$(SHLIB_EXT): src/vulkan/awzeal_qwen4_vulkan.c src/vulkan/awzeal_qwen4_vulkan.h src/vulkan/vk_min.h src/vulkan/awzeal_moe_spv.h | $(BUILD)
	$(CC) -O3 -fPIC $(SHLIB_CMD) -Wall -Wextra -Isrc -o $@ src/vulkan/awzeal_qwen4_vulkan.c -ldl -lm

# AMD ROCm/HIP backend (Strix Halo gfx1151 / RDNA 3+ Wave32; handles both /opt/rocm and TheRock venv SDKs)
CXX          ?= g++
HIPCC        ?= hipcc
HIP_ARCHS    ?= gfx1151
HIP_OFFLOAD  := $(foreach a,$(HIP_ARCHS),--offload-arch=$(a))
HIPCC_CFLAGS := -O3 -fPIC -x hip $(HIP_OFFLOAD) -D__HIP_PLATFORM_AMD__ -Wno-unused-result -Wno-unused-value -Isrc -Isrc/cuda
COMMA        := ,
HIP_LIB_PATH ?= $(shell ls /opt/venv/lib/python*/site-packages/_rocm_sdk_core/lib/libamdhip64.so.* /opt/rocm/lib/libamdhip64.so* /usr/lib/*/libamdhip64.so* 2>/dev/null | head -n1)
HIP_LIB_DIR  ?= $(dir $(HIP_LIB_PATH))
HIP_LIB_NAME ?= $(notdir $(HIP_LIB_PATH))
HIP_LDFLAGS  ?= $(if $(HIP_LIB_NAME),-L$(HIP_LIB_DIR) -Wl$(COMMA)-rpath$(COMMA)$(HIP_LIB_DIR) -l:$(HIP_LIB_NAME),-lamdhip64) -ldl -lm

$(BUILD)/libawzeal_hip.so: src/cuda/awzeal_cuda_hooks.cu src/cuda/awzeal_gpu_fwd.cu src/cuda/awzeal_batch.cu \
                           src/cuda/awzeal_mmproj.cu src/cuda/awzeal_worldmodel.cu \
                           src/cuda/awzeal_hip_compat.h src/cuda/awzeal_blas_compat.h src/portable/bonsai.h | $(BUILD)
	$(HIPCC) $(HIPCC_CFLAGS) -c src/cuda/awzeal_cuda_hooks.cu -o $(BUILD)/awzeal_hip.o
	$(CXX) -shared -o $@ $(BUILD)/awzeal_hip.o $(HIP_LDFLAGS)

$(BUILD)/libawzeal_qwen4_v2_hip.so: src/cuda/awzeal_qwen4_v2_unified.cu src/cuda/awzeal_qwen4_v2.cu src/cuda/awzeal_lb2.cu \
                                    src/cuda/awzeal_moe_coalesced.cuh src/cuda/awzeal_qwen4_mmproj.cuh \
                                    src/cuda/awzeal_lora.cuh src/cuda/awzeal_det_topk.cuh \
                                    src/cuda/awzeal_prefix_kv.cuh src/cuda/awzeal_mtp.cuh \
                                    src/cuda/awzeal_dflash2.cuh src/cuda/awzeal_spec.cuh \
                                    src/cuda/awzeal_hip_compat.h src/cuda/awzeal_blas_compat.h | $(BUILD)
	$(HIPCC) $(HIPCC_CFLAGS) -DAWZEAL_PREFIX_KV_BUILD=1 -DAWZEAL_DET_TOPK=1 -c src/cuda/awzeal_qwen4_v2_unified.cu -o $(BUILD)/awzeal_qwen4_v2_hip.o
	$(CXX) -shared -o $@ $(BUILD)/awzeal_qwen4_v2_hip.o $(HIP_LDFLAGS)

# libawzeal_cuda.so is one translation unit: cuda_hooks.cu #includes gpu_fwd.cu, which
# #includes batch.cu, mmproj.cu and worldmodel.cu.
$(BUILD)/libawzeal_cuda.so: src/cuda/awzeal_cuda_hooks.cu src/cuda/awzeal_gpu_fwd.cu src/cuda/awzeal_batch.cu \
                            src/cuda/awzeal_mmproj.cu src/cuda/awzeal_worldmodel.cu src/portable/bonsai.h | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -o $@ src/cuda/awzeal_cuda_hooks.cu -lcublas

$(BUILD)/libawzeal_embed.so: src/cuda/awzeal_embed.cu | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -o $@ $< -lcublas -ldl

$(BUILD)/libawzeal_stillness.so: src/stillness/awzeal_stillness.c src/cuda/awzeal_stillness.cu \
                                 src/stillness/awzeal_stillness.h src/stillness/awzeal_stillness_gguf.h \
                                 src/stillness/awzeal_stillness_internal.h | $(BUILD)
	$(CC) -O3 -fPIC $(CPU_ISA) -Wall -Wextra -DAWZ_STILLNESS_WITH_CUDA -Isrc -Isrc/stillness -c src/stillness/awzeal_stillness.c -o $(BUILD)/awzeal_stillness_cuda_core.o
	$(NVCC) $(NVCC_FLAGS) -Isrc/stillness -Xcompiler -Wall -o $@ src/cuda/awzeal_stillness.cu $(BUILD)/awzeal_stillness_cuda_core.o -lm

$(BUILD)/test_stillness_parity: tests/stillness/test_stillness_parity.c $(BUILD)/libawzeal_stillness.so | $(BUILD)
	$(CC) -O3 -Wall -Wextra -Isrc -o $@ tests/stillness/test_stillness_parity.c -L$(BUILD) -lawzeal_stillness $(RPATH_ORIGIN) -lm

# Unified AitherZeal-35B library (Prefix-KV + CoW + MTP + Speculative Decode + LB2B)
$(BUILD)/libawzeal_qwen4_v2.so: src/cuda/awzeal_qwen4_v2_unified.cu src/cuda/awzeal_qwen4_v2.cu \
                                src/cuda/awzeal_prefix_kv.cuh src/cuda/awzeal_mtp.cuh \
                                src/cuda/awzeal_spec.cuh | $(BUILD)
	$(NVCC) $(NVCC_FLAGS) -DAWZEAL_PREFIX_KV_BUILD=1 -DAWZEAL_DET_TOPK=1 -o $@ $< -lcublas

$(BUILD)/libawzeal_%.so: src/cuda/awzeal_%.cu | $(BUILD)
	@if grep -q 'NvInfer' $<; then \
	  echo $(NVCC) $(NVCC_FLAGS) -I$(TRT_INC) -o $@ $< -L$(TRT_LIB) $(TRT_LDLIB) -lcublas; \
	  $(NVCC) $(NVCC_FLAGS) -I$(TRT_INC) -o $@ $< -L$(TRT_LIB) $(TRT_LDLIB) -lcublas; \
	else \
	  echo $(NVCC) $(NVCC_FLAGS) -o $@ $< -lcublas; \
	  $(NVCC) $(NVCC_FLAGS) -o $@ $< -lcublas; \
	fi

install:
	install -d $(PREFIX)/out-bonsai
	install -m 0644 python/*.py python/*.html $(PREFIX)/
	for f in $(BUILD)/*.so; do install -m 0755 $$f $(PREFIX)/out-bonsai/; done
	[ ! -f $(BUILD)/awzeal-bench ] || install -m 0755 $(BUILD)/awzeal-bench $(PREFIX)/out-bonsai/

# Fails if the tree contains binaries, weights or engine plans.
check-tree:
	@! git ls-files 2>/dev/null | grep -E '\.(so|dylib|plan|bin|BIN|gguf|safetensors|onnx|kv|asmbin|bak)$$' || \
	  (echo "binary/weight file tracked"; exit 1)

clean:
	rm -rf $(BUILD)

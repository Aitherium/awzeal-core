# awzeal-core — Minimal-TCB C/CUDA Inference Core (GNU GPLv3)
# Build CPU core + CLI:   make cpu
# Build CUDA kernels:     make cuda CUDA_ARCH=sm_120
# Build everything:       make all

CC       ?= gcc
NVCC     ?= nvcc
CUDA_ARCH ?= sm_120

BUILD_DIR := build
CFLAGS_CORE := -O3 -fPIC -march=native -ffast-math -fno-math-errno -fno-trapping-math \
               -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Isrc
CFLAGS_CLI  := -O3 -Wall -Wextra -Isrc
NVCC_FLAGS  := -O3 -arch=$(CUDA_ARCH) --use_fast_math -Xcompiler -fPIC -Isrc -Isrc/cuda

.PHONY: all cpu cuda clean

all: cpu cuda

cpu: $(BUILD_DIR)/libawzeal_bonsai.so $(BUILD_DIR)/awzeal-bench

cuda: $(BUILD_DIR)/libawzeal_cuda.so $(BUILD_DIR)/libawzeal_embed.so $(BUILD_DIR)/libawzeal_whisper.so

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libawzeal_bonsai.so: src/portable/bonsai.c src/portable/bonsai.h src/portable/unicode_flags.h | $(BUILD_DIR)
	$(CC) $(CFLAGS_CORE) -shared -o $@ src/portable/bonsai.c -lm

$(BUILD_DIR)/awzeal-bench: src/cli/awzeal_bench.c $(BUILD_DIR)/libawzeal_bonsai.so | $(BUILD_DIR)
	$(CC) $(CFLAGS_CLI) -o $@ src/cli/awzeal_bench.c -L$(BUILD_DIR) -lawzeal_bonsai -Wl,-rpath,'$$ORIGIN' -ldl -lm -lpthread

$(BUILD_DIR)/libawzeal_cuda.so: src/cuda/awzeal_cuda_hooks.cu src/cuda/awzeal_gpu_fwd.cu \
                                src/cuda/awzeal_batch.cu src/cuda/awzeal_mmproj.cu \
                                src/cuda/awzeal_worldmodel.cu src/portable/bonsai.h | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -shared -o $@ src/cuda/awzeal_cuda_hooks.cu -lcublas

$(BUILD_DIR)/libawzeal_embed.so: src/cuda/awzeal_embed.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -shared -o $@ src/cuda/awzeal_embed.cu -lcublas -ldl

$(BUILD_DIR)/libawzeal_whisper.so: src/cuda/awzeal_whisper.cu | $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) -shared -o $@ src/cuda/awzeal_whisper.cu -lcublas

clean:
	rm -rf $(BUILD_DIR)

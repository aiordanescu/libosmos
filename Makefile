CC := gcc
# -MMD -MP: each object's headers recorded (build/*.d), so a changed header rebuilds what includes it
DEPFLAGS = -MMD -MP
CFLAGS = -Wall -Wextra -Werror -Iinclude -Isrc/model -Isrc/mem -O2 -g
LDLIBS := -lpthread -lm

AR := ar
ARFLAGS := rcs

SRC_DIR  := src
TEST_DIR := tests
OBJ_DIR  := build
BIN_DIR  := bin
LIB_DIR  := lib

# the host library is pure C; hip_*.c (the HIP runtime's C API) go into a library of their own, so no host test or
# sanitizer run links HIP (and cuda_*.c into the CUDA build's: cuda.mk)
SRCS := $(shell find $(SRC_DIR) -name '*.c' ! -name 'hip_*.c' ! -name 'cuda_*.c')
# libevt (the operator's, C, MIT): the forward's reads and osmos-serve's loop - its sources built into libosmos.a with
# this library's flags, so every test and sanitizer run covers it too. the submodule third_party/libevt (git submodule
# update --init; LIBEVT=<dir> builds against another checkout)
LIBEVT ?= third_party/libevt
EVT_SRCS := $(shell find $(LIBEVT)/src -name '*.c')
EVT_OBJS := $(patsubst $(LIBEVT)/src/%.c,$(OBJ_DIR)/libevt/%.o,$(EVT_SRCS))
override CFLAGS += -I$(LIBEVT)/include
HIP_SRCS := $(shell find $(SRC_DIR) -name 'hip_*.c')
# the NPU (0.7.0, include/osmos/npu/npu.h): NPU=1 builds src/npu/npu_xrt.cpp (XRT, libxrt-dev) into the HIP
# library and links XRT into its binaries; else its stub (hip_npu_none.c), and no XRT anywhere
NPU ?= 0
ifeq ($(NPU),1)
HIP_SRCS := $(filter-out $(SRC_DIR)/npu/hip_npu_none.c,$(HIP_SRCS))
NPU_OBJS := $(OBJ_DIR)/npu/npu_xrt.o
NPU_LIBS := -lxrt_coreutil
endif
HIP_OBJS := $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(HIP_SRCS))
# the kernels (HIP C++, gfx1151 only) behind their C interfaces, into the HIP library; no contraction but the fmaf
# a kernel writes, so a sum's rounding is the source's and the same in every instantiation
KERNEL_DIR := kernels
KERNEL_SRCS := $(filter-out $(KERNEL_DIR)/mm_fp4.hip,$(wildcard $(KERNEL_DIR)/*.hip))
KERNEL_OBJS := $(patsubst $(KERNEL_DIR)/%.hip,$(OBJ_DIR)/kernels/%.o,$(KERNEL_SRCS))
KERNEL_HDRS := $(wildcard $(KERNEL_DIR)/*.h)
GPU_TESTS := $(patsubst $(TEST_DIR)/gpu/%.hip, $(BIN_DIR)/gpu/%, $(filter-out $(TEST_DIR)/gpu/test_mm_fp4_gpu.hip,$(wildcard $(TEST_DIR)/gpu/*.hip)))
BENCH := $(patsubst tools/bench/%.hip, $(BIN_DIR)/bench/%, $(wildcard tools/bench/*.hip))
ROCM ?= /opt/rocm
HIPCC := $(ROCM)/bin/hipcc
# the HIP binaries find ROCm's libraries where they were built against (a RUNPATH: LD_LIBRARY_PATH still wins) - a
# ROCm outside the system's library path (a vendored SDK, ROCM=...) runs as built, not only /opt/rocm's in ld.so.conf
# -no-pie: the objects are not -fPIC, and ROCm 10.x's clang (TheRock) links PIE by default (ld.lld: relocation
# R_X86_64_32 cannot be used against local symbol; recompile with -fPIC)
HIP_RUNPATH := -Wl,-rpath,$(ROCM)/lib -Wl,--enable-new-dtags -no-pie
HIP_ARCH ?= gfx1151
OBJS := $(patsubst $(SRC_DIR)/%.c,$(OBJ_DIR)/%.o,$(SRCS))
TESTS := $(patsubst $(TEST_DIR)/%.c, $(BIN_DIR)/%, $(wildcard $(TEST_DIR)/*.c))

LIB := $(LIB_DIR)/libosmos.a
HIP_LIB := $(LIB_DIR)/libosmos_hip.a

all: $(LIB)

$(LIB): $(OBJS) $(EVT_OBJS) | $(LIB_DIR)
	$(AR) $(ARFLAGS) $@ $(filter %.o,$^)

$(OBJ_DIR)/libevt/%.o: $(LIBEVT)/src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

# made afresh: ar adds and replaces members, never drops one - an NPU=1 build's npu_xrt.o beside the stub after
# NPU=0 (or the stub beside it) would be a duplicate symbol. NPU's value recorded: a change rebuilds the archive
$(HIP_LIB): $(HIP_OBJS) $(KERNEL_OBJS) $(NPU_OBJS) $(OBJ_DIR)/npu.$(NPU) | $(LIB_DIR)
	rm -f $@
	$(AR) $(ARFLAGS) $@ $(filter %.o,$^)

$(OBJ_DIR)/npu.$(NPU):
	@mkdir -p $(OBJ_DIR)
	rm -f $(OBJ_DIR)/npu.0 $(OBJ_DIR)/npu.1
	touch $@

$(OBJ_DIR)/npu/npu_xrt.o: $(SRC_DIR)/npu/npu_xrt.cpp
	@mkdir -p $(dir $@)
	$(HIPCC) -O2 -Wall -Werror $(DEPFLAGS) -Iinclude -I$(SRC_DIR)/npu/include -c $< -o $@

# the CPU lane (src/cpu) and LSA reference (src/lsa/lsa.c): no contraction but the fmaf they write (as the kernels')
$(OBJ_DIR)/cpu/%.o: override CFLAGS += -ffp-contract=off -mavx2 -mfma -mf16c -I$(KERNEL_DIR)
$(OBJ_DIR)/lsa/lsa.o: override CFLAGS += -ffp-contract=off
$(OBJ_DIR)/model/adapter.o: override CFLAGS += -ffp-contract=off
$(OBJ_DIR)/model/adapter_extract.o: override CFLAGS += -ffp-contract=off
# test_cpu_q8's and test_cpu_lane's replays of lane.h's contract: their products each rounded, as the kernels'
$(BIN_DIR)/test_cpu_q8: override CFLAGS += -ffp-contract=off -I$(KERNEL_DIR)
$(BIN_DIR)/test_cpu_lane: override CFLAGS += -ffp-contract=off -I$(KERNEL_DIR)
# the loop's CPU reference (src/recur/ref*.c): the bridge kernels' sums repeated bit for bit - no contraction but the
# fmaf it writes, the kernels' shared headers (recur_math.h, lane.h). RECUR_BREAK=1 builds the loop's kernels and its
# reference deliberately wrong (RECUR_BREAK_FOR_TEST): their parity tests must fail (into another OBJ_DIR/BIN_DIR/LIB_DIR)
ifeq ($(RECUR_BREAK),1)
RECUR_DEFS := -DRECUR_BREAK_FOR_TEST
endif
$(OBJ_DIR)/recur/%.o: override CFLAGS += -ffp-contract=off -I$(KERNEL_DIR) $(RECUR_DEFS)
$(OBJ_DIR)/kernels/recur_%.o: KERNEL_DEFS := $(RECUR_DEFS)
# stb_image (third_party/stb, pinned: src/vision/image_stb.c) in its own object, its header a system one: its own code
# not held to this library's warnings
$(OBJ_DIR)/vision/image_stb.o: override CFLAGS += -isystem third_party/stb -Wno-unused-function
# test_qtype: the lane contract's ids (lane.h)
$(BIN_DIR)/test_qtype: override CFLAGS += -I$(KERNEL_DIR)

# the host code that calls the HIP runtime (hip_*.c): its headers
$(HIP_OBJS): CFLAGS += -I$(ROCM)/include -D__HIP_PLATFORM_AMD__ -Isrc/run -I$(KERNEL_DIR)

$(OBJ_DIR)/kernels/%.o: $(KERNEL_DIR)/%.hip
	@mkdir -p $(dir $@)
	$(HIPCC) -O2 -ffp-contract=off -Wall -Werror $(DEPFLAGS) $(KERNEL_DEFS) -Iinclude -I$(KERNEL_DIR) --offload-arch=$(HIP_ARCH) -c $< -o $@

$(OBJ_DIR)/%.o: $(SRC_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

# a test that counts the library's every allocation (tests/gpu/alloc_count.h): HIP's and HSA's allocators wrapped
ALLOC_COUNT_WRAP := -Wl,--wrap=hipMalloc,--wrap=hipFree,--wrap=hipHostMalloc,--wrap=hipHostFree,--wrap=hipHostRegister,--wrap=hipHostUnregister,--wrap=hsa_amd_memory_pool_allocate,--wrap=hsa_amd_memory_pool_free
$(BIN_DIR)/gpu/test_engine_ledger_gpu: GPU_TEST_LINK := $(ALLOC_COUNT_WRAP)
$(BIN_DIR)/gpu/test_vision_gpu: GPU_TEST_LINK := $(ALLOC_COUNT_WRAP)
$(BIN_DIR)/gpu/test_dq_all_families_gpu: GPU_TEST_INC := -DOSMOS_ALLOC_COUNT_WRAP
$(BIN_DIR)/gpu/test_dq_all_families_gpu: GPU_TEST_LINK := $(ALLOC_COUNT_WRAP)
$(BIN_DIR)/gpu/test_adapter_all_families_gpu: GPU_TEST_INC := -DOSMOS_ALLOC_COUNT_WRAP
$(BIN_DIR)/gpu/test_adapter_all_families_gpu: GPU_TEST_LINK := $(ALLOC_COUNT_WRAP)

$(BIN_DIR)/gpu/test_ds4_stage_ring_gpu: GPU_TEST_INC := -Isrc/ds4

$(BIN_DIR)/gpu/%: $(TEST_DIR)/gpu/%.hip $(LIB) $(HIP_LIB)
	@mkdir -p $(dir $@)
	@mkdir -p $(OBJ_DIR)/tests/gpu
	$(HIPCC) -O2 $(DEPFLAGS) -MF $(OBJ_DIR)/tests/gpu/$*.d -Iinclude -I$(KERNEL_DIR) $(GPU_TEST_INC) --offload-arch=$(HIP_ARCH) $< -L$(LIB_DIR) -losmos_hip -losmos -lhsa-runtime64 $(NPU_LIBS) $(HIP_RUNPATH) $(GPU_TEST_LINK) -o $@

# the bench tools (tools/bench/*.hip): built with the GPU's tests, so a change to what they call fails the build, not a
# bench run weeks later (0.7.1: nothing built them)
$(BIN_DIR)/bench/%: tools/bench/%.hip tools/bench/bench_common.h $(LIB) $(HIP_LIB)
	@mkdir -p $(dir $@)
	@mkdir -p $(OBJ_DIR)/tools/bench
	$(HIPCC) -O2 $(DEPFLAGS) -MF $(OBJ_DIR)/tools/bench/$*.d -Iinclude -I$(KERNEL_DIR) --offload-arch=$(HIP_ARCH) $< -L$(LIB_DIR) -losmos_hip -losmos -lhsa-runtime64 $(NPU_LIBS) -lpthread $(HIP_RUNPATH) -o $@

bench: $(BENCH)

calibrate-dense: $(BIN_DIR)/bench/calibrate_dense

# the server (tools/serve): the engine over stdin / stdout, maya's serve protocol; --parallel's loop libevt's (in
# libosmos.a, as above)
SERVE := $(BIN_DIR)/osmos-serve
SERVE_OBJS := $(patsubst tools/serve/%.c,$(OBJ_DIR)/tools/serve/%.o,$(wildcard tools/serve/*.c))
SERVE_HOST_OBJS := $(filter-out $(OBJ_DIR)/tools/serve/main.o $(OBJ_DIR)/tools/serve/vision.o,$(SERVE_OBJS))
$(OBJ_DIR)/tools/serve/%.o: tools/serve/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@
$(SERVE): $(SERVE_OBJS) $(LIB) $(HIP_LIB)
	@mkdir -p $(dir $@)
	$(HIPCC) $(SERVE_OBJS) -L$(LIB_DIR) -losmos_hip -losmos -lhsa-runtime64 $(NPU_LIBS) -lpthread $(HIP_RUNPATH) -o $@
serve: $(SERVE)

$(BIN_DIR)/test_serve_safety: $(TEST_DIR)/test_serve_safety.c $(SERVE_HOST_OBJS) $(LIB) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -Itools/serve -MF $(OBJ_DIR)/tests/test_serve_safety.d $< $(SERVE_HOST_OBJS) -L$(LIB_DIR) -losmos $(LDLIBS) -Wl,--wrap=engine_create -o $@

# osmos-vision (tools/vision): the vision encoder alone, for parity and speed (src/vision)
VISION := $(BIN_DIR)/osmos-vision
$(OBJ_DIR)/tools/vision/%.o: tools/vision/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@
$(VISION): $(OBJ_DIR)/tools/vision/main.o $(LIB) $(HIP_LIB)
	@mkdir -p $(dir $@)
	$(HIPCC) $< -L$(LIB_DIR) -losmos_hip -losmos -lhsa-runtime64 $(NPU_LIBS) -lpthread $(HIP_RUNPATH) -o $@
vision: $(VISION)

# osmos-api (tools/api): the engine as an OpenAI-compatible server - osmos-serve its child; host C only
API := $(BIN_DIR)/osmos-api
API_OBJS := $(patsubst tools/api/%.c,$(OBJ_DIR)/tools/api/%.o,$(wildcard tools/api/*.c))
API_LIB_OBJS := $(filter-out $(OBJ_DIR)/tools/api/main.o,$(API_OBJS))
$(OBJ_DIR)/tools/api/%.o: tools/api/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) -Isrc/text -c $< -o $@
$(API): $(API_OBJS) $(LIB)
	@mkdir -p $(dir $@)
	$(CC) $(API_OBJS) -L$(LIB_DIR) -losmos $(LDLIBS) -o $@
api: $(API)

# Cascade 3 (tools/cascade3): its own engine process beside osmos-serve, speaking the same protocol to osmos-api
CASCADE := $(BIN_DIR)/osmos-serve-cascade3
CASCADE_OBJS := $(OBJ_DIR)/tools/cascade3/main.o $(OBJ_DIR)/tools/cascade3/validate.o $(OBJ_DIR)/kernels/ops_sample.o
$(OBJ_DIR)/tools/cascade3/main.o: tools/cascade3/main.hip
	@mkdir -p $(dir $@)
	$(HIPCC) -O3 -std=c++17 -Wall -Werror $(DEPFLAGS) -Iinclude --offload-arch=$(HIP_ARCH) -c $< -o $@
$(OBJ_DIR)/tools/cascade3/validate.o: tools/cascade3/validate.cc
	@mkdir -p $(dir $@)
	$(CXX) -O2 -std=c++17 -Wall -Werror $(DEPFLAGS) -Iinclude -c $< -o $@
$(CASCADE): $(CASCADE_OBJS) $(LIB) | $(BIN_DIR)
	$(HIPCC) $(CASCADE_OBJS) -L$(LIB_DIR) -losmos $(LDLIBS) $(HIP_RUNPATH) -o $@
$(BIN_DIR)/test_cascade3_file: tools/cascade3/file_test.cc $(OBJ_DIR)/tools/cascade3/validate.o $(LIB) | $(BIN_DIR)
	$(CXX) -O2 -std=c++17 -Wall -Werror -Iinclude $(filter %.cc %.o,$^) -L$(LIB_DIR) -losmos $(LDLIBS) -o $@
cascade3: $(API) $(CASCADE) $(BIN_DIR)/test_cascade3_file

$(BIN_DIR)/test_api_safety: $(TEST_DIR)/test_api_safety.c $(API_LIB_OBJS) $(LIB) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -Itools/api -Isrc/text -MF $(OBJ_DIR)/tests/test_api_safety.d $< $(API_LIB_OBJS) -L$(LIB_DIR) -losmos $(LDLIBS) -o $@

# osmos-api against a fake engine (tests/api: the protocol's, scripted)
api-test: $(API)
	python3 tests/api/test_api.py

# requant_dspark (tools/requant): a drafter pack's experts requantized with ggml's quantizers (llama.cpp, MIT; its
# libggml-base built beside this checkout: cmake -S . -B build-ggml ... --target ggml-base)
GGML ?= ../llama.cpp
REQUANT := $(BIN_DIR)/requant_dspark
$(REQUANT): tools/requant/requant_dspark.c $(LIB) $(GGML)/build-ggml/ggml/src/libggml-base.a
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I$(GGML)/ggml/include $< $(LIB) $(GGML)/build-ggml/ggml/src/libggml-base.a -lstdc++ -lm -lpthread -o $@
REQUANT_INK2 := $(BIN_DIR)/requant_ink2
$(REQUANT_INK2): tools/requant/requant_ink2.c $(LIB) $(GGML)/build-ggml/ggml/src/libggml-base.a
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I$(GGML)/ggml/include $< $(LIB) $(GGML)/build-ggml/ggml/src/libggml-base.a -lstdc++ -lm -lpthread -o $@
REQUANT_INK2_MTP := $(BIN_DIR)/requant_ink2_mtp
$(REQUANT_INK2_MTP): tools/requant/requant_ink2_mtp.c $(GGML)/build-ggml/ggml/src/libggml-base.a
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -I$(GGML)/ggml/include $< $(GGML)/build-ggml/ggml/src/libggml-base.a -lstdc++ -lm -lpthread -o $@
requant: $(REQUANT) $(REQUANT_INK2) $(REQUANT_INK2_MTP)

# the GPU's tests built, not run (CI: no gfx1151 there)
gpu-build: $(GPU_TESTS) $(BENCH) $(SERVE) $(VISION) $(CASCADE)

# the GPU's tests (a gfx1151 and the model): exit 77 is a skip
gpu-tests: $(GPU_TESTS)
	@for t in $(GPU_TESTS); do \
		echo "→ $$t"; \
		$$t; rc=$$?; [ $$rc -eq 0 ] || [ $$rc -eq 77 ] || exit 1; \
	done

$(BIN_DIR)/%: $(TEST_DIR)/%.c $(LIB) | $(BIN_DIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -MF $(OBJ_DIR)/tests/$*.d $< -L$(LIB_DIR) -losmos $(LDLIBS) -o $@

$(OBJ_DIR) $(BIN_DIR) $(LIB_DIR):
	mkdir -p $@

$(TESTS): | $(OBJ_DIR)/tests

$(OBJ_DIR)/tests:
	mkdir -p $@

# the CUDA build: its own targets (make cuda, make cuda-tests), the same sources
include cuda.mk

-include $(shell find $(OBJ_DIR) -name '*.d' 2>/dev/null)

clean:
	rm -rf $(OBJ_DIR) $(BIN_DIR) $(LIB_DIR)

tests: $(TESTS)
	@echo "running tests..."
	@for t in $(TESTS); do \
		echo "→ $$t"; \
		$$t || exit 1; \
	done

# no leaks, no faults: the same tests under AddressSanitizer + LeakSanitizer + UndefinedBehaviorSanitizer, then
# ThreadSanitizer
asan:
	$(MAKE) clean
	$(MAKE) CFLAGS="-Wall -Wextra -Werror -Iinclude -Isrc/model -Isrc/mem -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all" LDLIBS="-lpthread -lm -fsanitize=address,undefined" tests

tsan:
	$(MAKE) clean
	$(MAKE) CFLAGS="-Wall -Wextra -Werror -Iinclude -Isrc/model -Isrc/mem -O1 -g -fsanitize=thread" LDLIBS="-lpthread -lm -fsanitize=thread" tests

.PHONY: all clean tests asan tsan gpu-tests gpu-build serve requant api api-test vision bench calibrate-dense

# Build the NPN classification tools (sources in src/ and baselines/; binaries in this directory).
#   make            CPU tools (npn_canon with OpenMP, benchmark generators, references)
#   make gpu        GPU version npn_canon_gpu (needs CUDA; see NVCC / CUDA_ARCH below)
#   make clean      remove binaries
# Requirements: g++ >= 9 (C++17 with <filesystem>), OpenMP; run ./setup_third_party.sh first.
# A different compiler: make CXX=/path/to/g++

GNN      := third_party/GNN-NPN
MT       := $(GNN)/third-party/mockturtle
MT_LIB   := $(MT)/lib

KITTY_INC := -I$(MT_LIB)/kitty
# mockturtle + its bundled libs, and GNN-NPN's wrapper/cut.hpp
MT_INC    := -I$(MT)/include -I$(GNN)/wrapper $(foreach d,$(wildcard $(MT_LIB)/*/),-I$(d:/=))
MT_DEFS   := -DLIN64 -DABC_NAMESPACE=pabc -DABC_NO_USE_READLINE -DDISABLE_NAUTY -DFMT_HEADER_ONLY

BINS := gen_tt gen_big gen_classes npn_canon npn_canon_prof npn_ties abdollahi bdd_size small_ref
GPU_BINS := npn_canon_gpu

all: $(BINS)

# Benchmark generators (mockturtle cut enumeration on EPFL AIGs)
gen_tt gen_big: %: src/%.cpp
	$(CXX) -O2 -std=c++17 $(MT_DEFS) $(MT_INC) $< -o $@ -lstdc++fs

# Exhaustive reference for 2-5 inputs (kitty's exact NPN canonization)
small_ref: src/small_ref.cpp
	$(CXX) -O3 -std=c++17 $(KITTY_INC) $< -o $@

gen_classes: src/gen_classes.cpp
	$(CXX) -O3 -march=native -std=c++17 $(MT_DEFS) $(MT_INC) $< -o $@ -lstdc++fs

# Our exact canonicalizer (OpenMP over functions: OMP_NUM_THREADS, NPN_SCHED=static, NPN_CHUNK=k)
npn_canon: src/npn_canon.cpp
	$(CXX) -O3 -march=native -std=c++17 -fopenmp $(KITTY_INC) $< -o $@

# Same, with per-stage timers (single-threaded; NPN_PROF_OUT=file writes per-function stage times)
npn_canon_prof: src/npn_canon.cpp
	$(CXX) -O3 -march=native -std=c++17 -DNPN_PROF $(KITTY_INC) $< -o $@

# GPU version.  Host side uses OpenMP (OMP_NUM_THREADS).
#   NVCC       nvcc to use (default: the one on PATH)
#   CUDA_ARCH  sm_120 (RTX 5090, default), sm_90 (H100), sm_86 (RTX 3090 / A6000)
#   MARCH      host -march flag (set e.g. -march=znver4 when the build and run hosts differ)
NVCC        ?= $(shell command -v nvcc 2>/dev/null || echo nvcc)
CUDA_ARCH   ?= sm_120
CUDA_HOME   ?= $(abspath $(dir $(NVCC))..)
CUDA_LIBDIR ?= $(firstword $(wildcard $(CUDA_HOME)/lib64 $(CUDA_HOME)/lib))
MARCH       ?= -march=native
GPU_DEFS    ?=
gpu: $(GPU_BINS)
npn_canon_gpu: src/npn_canon.cpp src/npn_gpu.cu src/npn_gpu.h
	$(NVCC) -O3 -arch=$(CUDA_ARCH) -fmad=false -ccbin $(CXX) -std=c++17 -c src/npn_gpu.cu -o npn_gpu.o
	$(CXX) -O3 $(MARCH) -std=c++17 -fopenmp -DNPN_GPU $(GPU_DEFS) $(KITTY_INC) -I$(CUDA_HOME)/include src/npn_canon.cpp npn_gpu.o \
	  -o $@ -L$(CUDA_LIBDIR) -Wl,-rpath,$(CUDA_LIBDIR) -lcudart -ldl

# Candidate-count estimator (no external headers)
npn_ties: src/npn_ties.cpp
	$(CXX) -O2 -std=c++17 -include functional $< -o $@

# Abdollahi & Pedram re-implementation (leaf counts)
abdollahi: baselines/abdollahi.cpp
	$(CXX) -O3 -march=native -std=c++17 $(KITTY_INC) $< -o $@

# BDD size measurement
bdd_size: src/bdd_size.cpp
	$(CXX) -O3 -march=native -std=c++17 $(KITTY_INC) $< -o $@

clean:
	rm -f $(BINS) $(GPU_BINS) npn_gpu.o

.PHONY: all gpu clean

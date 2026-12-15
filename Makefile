# =============================================================================
# Makefile - builds the four programs into ./bin
#
#   make            build everything (needs g++ and nvcc)
#   make cpu        build only the CPU programs (no CUDA toolkit needed)
#   make emulator-test   run the CUDA kernels on the CPU under ThreadSanitizer
#                        (checks correctness + absence of data races, no GPU needed)
#   make clean      delete ./bin
#
# GPU architecture: by default nvcc compiles for the GPU in THIS machine
# (-arch=native, needs CUDA >= 11.5 and a visible GPU). On a machine without
# a GPU, or to target a specific card, override it, e.g.
#   make CUDA_ARCH="-arch=sm_86"      # RTX 30xx
#   make CUDA_ARCH="-arch=sm_75"      # GTX 16xx / RTX 20xx / T4
# =============================================================================
CXX       ?= g++
NVCC      ?= nvcc
CXXFLAGS  ?= -O3 -std=c++17 -Wall -Wextra
NVCCFLAGS ?= -O3 -std=c++17 -Xcompiler -Wall
CUDA_ARCH ?= -arch=native

BIN := bin
SRC := src

CPU_PROGRAMS := $(BIN)/generate_input $(BIN)/conv_seq $(BIN)/compare_files

.PHONY: all cpu emulator-test clean

all: cpu $(BIN)/conv_cuda

cpu: $(CPU_PROGRAMS)

$(BIN):
	mkdir -p $(BIN)

$(BIN)/generate_input: $(SRC)/generate_input.cpp $(SRC)/matrix_io.cpp $(SRC)/matrix_io.hpp $(SRC)/timer.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -o $@ $(SRC)/generate_input.cpp $(SRC)/matrix_io.cpp

$(BIN)/conv_seq: $(SRC)/conv_seq.cpp $(SRC)/matrix_io.cpp $(SRC)/matrix_io.hpp $(SRC)/convolution.hpp $(SRC)/timer.hpp | $(BIN)
	$(CXX) $(CXXFLAGS) -o $@ $(SRC)/conv_seq.cpp $(SRC)/matrix_io.cpp

$(BIN)/compare_files: $(SRC)/compare_files.cpp | $(BIN)
	$(CXX) $(CXXFLAGS) -o $@ $(SRC)/compare_files.cpp

$(BIN)/conv_cuda: $(SRC)/conv_cuda.cu $(SRC)/conv_kernels.cuh $(SRC)/matrix_io.cpp $(SRC)/matrix_io.hpp $(SRC)/convolution.hpp $(SRC)/timer.hpp | $(BIN)
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) -o $@ $(SRC)/conv_cuda.cu $(SRC)/matrix_io.cpp

# Kernel emulator (tests/kernel_emulator.cpp): needs C++20 (std::barrier).
# ThreadSanitizer needs ASLR disabled on recent Linux kernels -> setarch -R.
$(BIN)/kernel_emulator: tests/kernel_emulator.cpp $(SRC)/conv_kernels.cuh $(SRC)/convolution.hpp | $(BIN)
	$(CXX) -std=c++20 -O1 -g -fsanitize=thread -Wall -Wextra -o $@ tests/kernel_emulator.cpp

emulator-test: $(BIN)/kernel_emulator
	@if command -v setarch >/dev/null 2>&1; then setarch -R $(BIN)/kernel_emulator; \
	 else $(BIN)/kernel_emulator; fi

clean:
	rm -rf $(BIN)

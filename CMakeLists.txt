# =============================================================================
# CMakeLists.txt - alternative to the Makefile (handy on Windows / Visual Studio)
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
#   cmake --build build --config Release
#
# The executables are placed in ./bin (same place as with make), so the
# scripts in ./scripts work unchanged. Without a CUDA toolkit only the CPU
# programs are built.
# =============================================================================
cmake_minimum_required(VERSION 3.18)
project(inplace_convolution LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Put every executable in <repo>/bin, also for multi-config generators (MSVC).
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/bin)
foreach(cfg Debug Release RelWithDebInfo MinSizeRel)
  string(TOUPPER ${cfg} CFG)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${CFG} ${CMAKE_SOURCE_DIR}/bin)
endforeach()

add_executable(generate_input src/generate_input.cpp src/matrix_io.cpp)
add_executable(conv_seq       src/conv_seq.cpp src/matrix_io.cpp)
add_executable(compare_files  src/compare_files.cpp)

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # "native" = the GPU of this machine (CMake >= 3.24); override with
    # -DCMAKE_CUDA_ARCHITECTURES=86 (for example) if needed.
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
      set(CMAKE_CUDA_ARCHITECTURES native)
    else()
      set(CMAKE_CUDA_ARCHITECTURES 75 86)   # CUDA 13 dropped compute capability < 7.5
    endif()
  endif()
  add_executable(conv_cuda src/conv_cuda.cu src/matrix_io.cpp)
else()
  message(WARNING "No CUDA compiler found: building only the CPU programs.")
endif()

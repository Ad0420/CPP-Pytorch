cmake_minimum_required(VERSION 3.30)
project(cppt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Compiler flags for arm64 / Apple Silicon.
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "arm64")
    add_compile_options(-O3 -march=armv8.4-a+simd)
endif()
add_compile_options(-Wall -Wextra)

# Google Benchmark, fetched at configure time (no system install needed).
include(FetchContent)
set(BENCHMARK_ENABLE_TESTING     OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_GTEST_TESTS OFF CACHE BOOL "" FORCE)
set(BENCHMARK_ENABLE_INSTALL     OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG        v1.9.1
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(benchmark)

# GoogleTest (brew install googletest).
find_package(GTest REQUIRED)

# Apple Accelerate framework, used for GEMM.
find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)

# Header-only interface for now; implementations are added under src/.
add_library(cppt_core INTERFACE)
target_include_directories(cppt_core INTERFACE ${CMAKE_SOURCE_DIR}/include)
target_compile_features(cppt_core INTERFACE cxx_std_20)

add_subdirectory(src)
add_subdirectory(tests)

# bench/ links a benchmark executable; include it only once its source is present.
if(EXISTS ${CMAKE_SOURCE_DIR}/bench/elementwise_bench.cpp)
    add_subdirectory(bench)
endif()

# examples/ holds small runnable demos (e.g. the autograd MLP train step).
if(EXISTS ${CMAKE_SOURCE_DIR}/examples/mlp_train.cpp)
    add_subdirectory(examples)
endif()

# Optional pybind11 module so the Python harness can call cppt directly. Built
# only when requested; keeps the library itself free of any Python dependency.
option(CPPT_BUILD_PYTHON "Build the pybind11 binding for the benchmark harness" OFF)
if(CPPT_BUILD_PYTHON)
    # Use CMake's modern FindPython (module linking, no libpython needed) so the
    # binding builds against a venv interpreter out of the box.
    set(PYBIND11_FINDPYTHON ON)
    FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG        v2.13.6
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(pybind11)
    add_subdirectory(python)
endif()

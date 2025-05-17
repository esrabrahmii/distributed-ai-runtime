cmake_minimum_required(VERSION 3.25)
project(airt
    VERSION 0.1.0
    DESCRIPTION "Distributed AI Runtime — mini PyTorch-style runtime in C++"
    LANGUAGES CXX C    # C is needed by LLVM's FindFFI module
)

# ─── Global compiler settings ────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Apple Silicon goodies
if(CMAKE_HOST_SYSTEM_PROCESSOR STREQUAL "arm64")
    add_compile_options(-mcpu=apple-m1)  # safe baseline; M4 picks up its own ext via auto
endif()

add_compile_options(-Wall -Wextra -Wpedantic)
add_compile_options($<$<CONFIG:Release>:-O3>)

# ─── Optional LLVM (for the JIT phase) ───────────────────────────────────────
option(AIRT_ENABLE_JIT "Build with LLVM JIT support" ON)
set(AIRT_HAVE_LLVM OFF)
if(AIRT_ENABLE_JIT)
    # Pick up Homebrew LLVM by default on macOS arm64
    if(NOT DEFINED LLVM_DIR AND EXISTS "/opt/homebrew/opt/llvm/lib/cmake/llvm")
        set(LLVM_DIR "/opt/homebrew/opt/llvm/lib/cmake/llvm" CACHE PATH "" FORCE)
    endif()
    find_package(LLVM CONFIG QUIET)
    if(LLVM_FOUND)
        set(AIRT_HAVE_LLVM ON)
        message(STATUS "Found LLVM ${LLVM_PACKAGE_VERSION} at ${LLVM_DIR}")
        llvm_map_components_to_libnames(LLVM_AIRT_LIBS
            core support irreader orcjit executionengine native
        )
    else()
        message(STATUS "LLVM not found — JIT phase disabled (build the rest)")
    endif()
endif()

# ─── Dependencies via FetchContent (no global install required) ──────────────
include(FetchContent)
set(FETCHCONTENT_QUIET OFF)

# Eigen (header-only)
FetchContent_Declare(
    eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    GIT_SHALLOW TRUE
)
set(EIGEN_BUILD_DOC OFF CACHE INTERNAL "")
set(EIGEN_BUILD_TESTING OFF CACHE INTERNAL "")
set(BUILD_TESTING OFF CACHE INTERNAL "")
FetchContent_MakeAvailable(eigen)

# GoogleTest
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
    GIT_SHALLOW TRUE
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

# Google Benchmark
FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.9.0
    GIT_SHALLOW TRUE
)
set(BENCHMARK_ENABLE_TESTING OFF CACHE INTERNAL "")
set(BENCHMARK_ENABLE_INSTALL OFF CACHE INTERNAL "")
set(BENCHMARK_INSTALL_DOCS OFF CACHE INTERNAL "")
FetchContent_MakeAvailable(benchmark)

# ─── airt library (header-only on day 1) ─────────────────────────────────────
add_library(airt INTERFACE)
target_include_directories(airt INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_link_libraries(airt INTERFACE Eigen3::Eigen)
target_compile_features(airt INTERFACE cxx_std_20)

if(AIRT_HAVE_LLVM)
    target_include_directories(airt INTERFACE ${LLVM_INCLUDE_DIRS})
    target_link_libraries(airt INTERFACE ${LLVM_AIRT_LIBS})
    target_compile_definitions(airt INTERFACE AIRT_HAVE_LLVM=1)
    # LLVM headers use RTTI conventions that don't trip our stricter flags
    target_compile_options(airt INTERFACE -Wno-unused-parameter)
endif()

# ─── Tests, examples, benchmarks ─────────────────────────────────────────────
add_subdirectory(apps/worker)
enable_testing()
add_subdirectory(tests)
add_subdirectory(examples)
add_subdirectory(benchmarks)

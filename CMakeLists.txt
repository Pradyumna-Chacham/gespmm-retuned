cmake_minimum_required(VERSION 3.24)
project(gespmm_retuned LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# CUDA is optional so the CPU side (and CI tests) builds on machines without nvcc.
option(GESPMM_ENABLE_CUDA "Build GPU targets" ON)
# A directory with another selector_generated.hpp (and selector_cases.inc) that takes precedence
# over include/: phase 2 builds the held-out X10 binary against the train-split model this way,
# without touching the tree.
set(GESPMM_SELECTOR_DIR "" CACHE PATH "Directory overriding include/selector_generated.hpp")

include(CheckLanguage)
if(GESPMM_ENABLE_CUDA)
  check_language(CUDA)
endif()
if(GESPMM_ENABLE_CUDA AND CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    # Pascal (P4000) . Turing (2080S) . Ampere (A4000) . Ada (4060Ti) . Blackwell (5060Ti)
    set(CMAKE_CUDA_ARCHITECTURES 61 75 86 89 120)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  # sm_61 is deprecated (still supported) in CUDA 12.9; we keep it for the Pascal comparison.
  string(APPEND CMAKE_CUDA_FLAGS " -Wno-deprecated-gpu-targets")
  find_package(CUDAToolkit REQUIRED)
  set(GESPMM_HAVE_CUDA ON)
  message(STATUS "GPU targets enabled (CUDA ${CMAKE_CUDA_COMPILER_VERSION}, archs ${CMAKE_CUDA_ARCHITECTURES})")
else()
  set(GESPMM_HAVE_CUDA OFF)
  message(STATUS "GPU targets disabled (no CUDA compiler found)")
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)

# Provenance: generated/git_version.h holds the current commit (+ "-dirty"), refreshed every build.
set(GESPMM_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
file(MAKE_DIRECTORY ${GESPMM_GEN_DIR})
add_custom_target(git_version
  COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -DOUT=${GESPMM_GEN_DIR}/git_version.h
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/GitVersion.cmake
  BYPRODUCTS ${GESPMM_GEN_DIR}/git_version.h
  COMMENT "Stamping git commit")

add_library(gespmm_common INTERFACE)
target_include_directories(gespmm_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include ${GESPMM_GEN_DIR})
target_link_libraries(gespmm_common INTERFACE OpenMP::OpenMP_CXX)
add_dependencies(gespmm_common git_version)

# ---------------------------------------------------------------- tools
foreach(tool mtx2csr features gen_synth relabel)
  add_executable(${tool} tools/${tool}.cpp)
  target_link_libraries(${tool} PRIVATE gespmm_common)
endforeach()

# ---------------------------------------------------------------- CPU (OpenMP + MKL)
set(GESPMM_CPU_MARCH "native" CACHE STRING "-march for the CPU kernels (ARC turin nodes: znver4)")
option(GESPMM_ENABLE_MKL "Build the MKL baseline when MKL is found" ON)

add_library(gespmm_cpu STATIC cpu/spmm_cpu.cpp cpu/spmm_avx512.cpp cpu/spmm_avx2.cpp cpu/spmm_scalar.cpp)
target_include_directories(gespmm_cpu PUBLIC cpu)
target_link_libraries(gespmm_cpu PUBLIC gespmm_common)
target_compile_options(gespmm_cpu PRIVATE -march=${GESPMM_CPU_MARCH})
# Same source, three vectorisation flavours (the SIMD ablation). x86-only flags are guarded so the
# code still builds (and tests) on other hosts.
set_source_files_properties(cpu/spmm_scalar.cpp PROPERTIES COMPILE_OPTIONS "-fno-tree-vectorize;-fno-tree-slp-vectorize")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(cpu/spmm_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mprefer-vector-width=512")
  set_source_files_properties(cpu/spmm_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mno-avx512f")
endif()

if(GESPMM_ENABLE_MKL)
  find_path(MKL_INCLUDE_DIR mkl.h HINTS $ENV{CONDA_PREFIX}/include $ENV{MKLROOT}/include)
  find_library(MKL_RT_LIB mkl_rt HINTS $ENV{CONDA_PREFIX}/lib $ENV{MKLROOT}/lib)
  if(MKL_INCLUDE_DIR AND MKL_RT_LIB)
    target_include_directories(gespmm_cpu PUBLIC ${MKL_INCLUDE_DIR})
    target_link_libraries(gespmm_cpu PUBLIC ${MKL_RT_LIB})
    target_compile_definitions(gespmm_cpu PUBLIC GESPMM_HAVE_MKL)
    message(STATUS "MKL baseline enabled (${MKL_RT_LIB})")
  else()
    message(STATUS "MKL not found: CPU MKL baseline disabled")
  endif()
endif()

# AOCL-Sparse baseline (C2): built from source by scripts/arc/build_aocl.sh into $HOME/aocl/<version>
set(GESPMM_AOCL_VERSION "6.0.0" CACHE STRING "AOCL-Sparse release tag installed under GESPMM_AOCL_DIR")
option(GESPMM_ENABLE_AOCL "Build the AOCL-Sparse baseline when found" ON)
set(GESPMM_AOCL_DIR "$ENV{HOME}/aocl/${GESPMM_AOCL_VERSION}" CACHE PATH "AOCL install prefix (build_aocl.sh)")
if(GESPMM_ENABLE_AOCL)
  find_path(AOCL_INCLUDE_DIR aoclsparse.h HINTS ${GESPMM_AOCL_DIR}/include NO_DEFAULT_PATH)
  find_library(AOCL_SPARSE_LIB aoclsparse HINTS ${GESPMM_AOCL_DIR}/lib ${GESPMM_AOCL_DIR}/lib64 NO_DEFAULT_PATH)
  if(AOCL_INCLUDE_DIR AND AOCL_SPARSE_LIB)
    target_include_directories(gespmm_cpu PUBLIC ${AOCL_INCLUDE_DIR})
    target_link_libraries(gespmm_cpu PUBLIC ${AOCL_SPARSE_LIB})
    get_filename_component(AOCL_LIB_DIR ${AOCL_SPARSE_LIB} DIRECTORY)
    set_target_properties(gespmm_cpu PROPERTIES INTERFACE_LINK_DIRECTORIES "${AOCL_LIB_DIR}")
    target_link_options(gespmm_cpu PUBLIC "-Wl,-rpath,${AOCL_LIB_DIR}"
      "-Wl,-rpath,${GESPMM_AOCL_DIR}/utils/lib" "-Wl,-rpath,${GESPMM_AOCL_DIR}/utils/lib64"
      "-Wl,-rpath,${GESPMM_AOCL_DIR}/blis/lib" "-Wl,-rpath,${GESPMM_AOCL_DIR}/libflame/lib"
      "-Wl,-rpath,${GESPMM_AOCL_DIR}/libflame/lib64")
    target_compile_definitions(gespmm_cpu PUBLIC GESPMM_HAVE_AOCL GESPMM_AOCL_VERSION="${GESPMM_AOCL_VERSION}")
    message(STATUS "AOCL-Sparse baseline enabled (${AOCL_SPARSE_LIB}, ${GESPMM_AOCL_VERSION})")
  else()
    message(STATUS "AOCL-Sparse not found in ${GESPMM_AOCL_DIR}: CPU AOCL baseline disabled")
  endif()
endif()

add_executable(bench_cpu cpu/bench_cpu.cpp)
target_link_libraries(bench_cpu PRIVATE gespmm_cpu)
target_compile_options(bench_cpu PRIVATE -march=${GESPMM_CPU_MARCH})
target_compile_definitions(bench_cpu PRIVATE GESPMM_CPU_MARCH="${GESPMM_CPU_MARCH}")

# ---------------------------------------------------------------- GPU
if(GESPMM_HAVE_CUDA)
  add_executable(hello_gpu gpu/hello_gpu.cu)
  target_link_libraries(hello_gpu PRIVATE gespmm_common CUDA::cudart)

  add_executable(bench_gpu gpu/bench_gpu.cu)
  target_include_directories(bench_gpu PRIVATE gpu)
  target_link_libraries(bench_gpu PRIVATE gespmm_common CUDA::cudart CUDA::cusparse CUDA::nvml CUDA::cuda_driver)
  # OpenMP::OpenMP_CXX only adds -fopenmp for C++ sources; the host-side validator in this .cu
  # file needs it too. Per-thread default stream: every launch (including the authors' verbatim
  # stream-0 launches) goes to cudaStreamPerThread, which can be captured into a CUDA graph.
  target_compile_options(bench_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp --default-stream per-thread>)

  # G11: optional external baselines (dgSPARSE's libgespmm.a, Sputnik's libsputnik.so), both off unless a directory is given
  set(GESPMM_DGSPARSE_DIR "" CACHE PATH "dgSPARSE checkout with src/ge-spmm/libgespmm.a built (--default-stream per-thread); empty = off")
  set(GESPMM_SPUTNIK_DIR "" CACHE PATH "Sputnik checkout with build/sputnik/libsputnik.so built; empty = off")
  set(GESPMM_SPUTNIK_DEPS "${GESPMM_SPUTNIK_DIR}/../deps" CACHE PATH "prefix holding Sputnik's glog (lib/); used for the build RPATH")
  if(GESPMM_DGSPARSE_DIR)
    if(NOT EXISTS "${GESPMM_DGSPARSE_DIR}/src/ge-spmm/libgespmm.a")
      message(FATAL_ERROR "GESPMM_DGSPARSE_DIR is set but ${GESPMM_DGSPARSE_DIR}/src/ge-spmm/libgespmm.a does not exist (build dgSPARSE first)")
    endif()
    target_include_directories(bench_gpu PRIVATE ${GESPMM_DGSPARSE_DIR}/src/ge-spmm)
    target_link_libraries(bench_gpu PRIVATE ${GESPMM_DGSPARSE_DIR}/src/ge-spmm/libgespmm.a)
    target_compile_definitions(bench_gpu PRIVATE GESPMM_HAVE_DGSPARSE=1)
    message(STATUS "dgSPARSE: enabled (${GESPMM_DGSPARSE_DIR}/src/ge-spmm/libgespmm.a)")
  else()
    message(STATUS "dgSPARSE: off (set GESPMM_DGSPARSE_DIR to enable)")
  endif()
  if(GESPMM_SPUTNIK_DIR)
    if(NOT EXISTS "${GESPMM_SPUTNIK_DIR}/build/sputnik/libsputnik.so")
      message(FATAL_ERROR "GESPMM_SPUTNIK_DIR is set but ${GESPMM_SPUTNIK_DIR}/build/sputnik/libsputnik.so does not exist (build Sputnik first)")
    endif()
    target_include_directories(bench_gpu PRIVATE ${GESPMM_SPUTNIK_DIR})
    target_link_libraries(bench_gpu PRIVATE ${GESPMM_SPUTNIK_DIR}/build/sputnik/libsputnik.so)
    target_compile_definitions(bench_gpu PRIVATE GESPMM_HAVE_SPUTNIK=1)
    set_property(TARGET bench_gpu APPEND PROPERTY BUILD_RPATH "${GESPMM_SPUTNIK_DIR}/build/sputnik" "${GESPMM_SPUTNIK_DEPS}/lib")
    message(STATUS "Sputnik: enabled (${GESPMM_SPUTNIK_DIR}/build/sputnik/libsputnik.so, glog from ${GESPMM_SPUTNIK_DEPS}/lib)")
  else()
    message(STATUS "Sputnik: off (set GESPMM_SPUTNIK_DIR to enable)")
  endif()

  # GPU correctness sweep over every kernel configuration (label "gpu": CI has no GPU, runs ctest -LE gpu)
  add_executable(test_kernels tests/test_kernels.cu)
  target_include_directories(test_kernels PRIVATE gpu tests)
  target_link_libraries(test_kernels PRIVATE gespmm_common CUDA::cudart)
  target_compile_options(test_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
endif()

# ---------------------------------------------------------------- tests
enable_testing()
foreach(t smoke csr reference generator selector rulebook relabel merge_path)
  add_executable(test_${t} tests/test_${t}.cpp)
  target_link_libraries(test_${t} PRIVATE gespmm_common)
  add_test(NAME ${t} COMMAND test_${t})
endforeach()
target_include_directories(test_selector PRIVATE tests)  # selector_cases.inc
target_include_directories(test_rulebook PRIVATE tests)  # rulebook_cases.inc
if(GESPMM_SELECTOR_DIR)
  message(STATUS "Selector header from ${GESPMM_SELECTOR_DIR}")
  # (the dir may also hold rulebook_generated.hpp / rulebook_cases.inc, the nov2026 rulebook; a header
  # it lacks comes from include/ and tests/ as before)
  target_include_directories(test_selector BEFORE PRIVATE ${GESPMM_SELECTOR_DIR})
  target_include_directories(test_rulebook BEFORE PRIVATE ${GESPMM_SELECTOR_DIR})
  if(TARGET bench_gpu)
    target_include_directories(bench_gpu BEFORE PRIVATE ${GESPMM_SELECTOR_DIR})
  endif()
endif()
# CPU kernels are built with -march=${GESPMM_CPU_MARCH}: label "cpu" so hosts that can't run that ISA
# (e.g. the ARC login node when building for znver4) can skip them with -LE cpu.
add_executable(test_cpu tests/test_cpu.cpp)
target_link_libraries(test_cpu PRIVATE gespmm_cpu)
add_test(NAME cpu COMMAND test_cpu)
set_tests_properties(cpu PROPERTIES LABELS cpu TIMEOUT 600)
if(GESPMM_HAVE_CUDA)
  add_test(NAME kernels COMMAND test_kernels)
  set_tests_properties(kernels PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 TIMEOUT 1800)
endif()

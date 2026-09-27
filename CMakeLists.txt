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
option(GESPMM_LDG_ABLATION "Also instantiate LDG=false kernels" OFF)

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
foreach(tool mtx2csr features gen_synth)
  add_executable(${tool} tools/${tool}.cpp)
  target_link_libraries(${tool} PRIVATE gespmm_common)
endforeach()

# ---------------------------------------------------------------- GPU
if(GESPMM_HAVE_CUDA)
  add_executable(hello_gpu gpu/hello_gpu.cu)
  target_link_libraries(hello_gpu PRIVATE gespmm_common CUDA::cudart)

  add_executable(bench_gpu gpu/bench_gpu.cu)
  target_include_directories(bench_gpu PRIVATE gpu)
  target_link_libraries(bench_gpu PRIVATE gespmm_common CUDA::cudart CUDA::cusparse)
  # OpenMP::OpenMP_CXX only adds -fopenmp for C++ sources; the host-side validator in this .cu
  # file needs it too.
  target_compile_options(bench_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)

  # GPU correctness sweep over every kernel configuration (label "gpu": CI has no GPU, runs ctest -LE gpu)
  add_executable(test_kernels tests/test_kernels.cu)
  target_include_directories(test_kernels PRIVATE gpu tests)
  target_link_libraries(test_kernels PRIVATE gespmm_common CUDA::cudart)
  target_compile_options(test_kernels PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
endif()

# ---------------------------------------------------------------- tests
enable_testing()
foreach(t smoke csr reference generator)
  add_executable(test_${t} tests/test_${t}.cpp)
  target_link_libraries(test_${t} PRIVATE gespmm_common)
  add_test(NAME ${t} COMMAND test_${t})
endforeach()
if(GESPMM_HAVE_CUDA)
  add_test(NAME kernels COMMAND test_kernels)
  set_tests_properties(kernels PROPERTIES LABELS gpu SKIP_RETURN_CODE 77 TIMEOUT 1800)
endif()

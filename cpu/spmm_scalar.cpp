// Vectorisation flavour "scalar" of the CPU kernels; flags are set per file in CMakeLists.txt.
#define GESPMM_CPU_NS scalar
#define GESPMM_NO_SIMD
#include "spmm_kernels.inc"

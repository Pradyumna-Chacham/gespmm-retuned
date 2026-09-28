// Vectorisation flavour "avx512" of the CPU kernels; flags are set per file in CMakeLists.txt.
#define GESPMM_CPU_NS avx512
#include "spmm_kernels.inc"
